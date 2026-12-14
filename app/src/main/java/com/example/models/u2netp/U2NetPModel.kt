package com.example.models.u2netp

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.os.SystemClock
import com.example.benchmark.core.CandidateModel
import com.example.benchmark.core.FishSegmentationModel
import com.example.benchmark.core.InferenceBackend
import com.example.benchmark.core.ModelInitOutcome
import com.example.benchmark.core.NativeResourceCounter
import com.example.benchmark.core.RawSegmentationResult
import com.example.benchmark.core.RoiGeometryMode
import com.example.benchmark.core.SegmentationRequest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Model C: U²-NetP (Salient Object Detection, 320x320) operating inside expanded Fish Detector ROI.
 * Supports C1_STRETCH (direct stretch to 320x320) vs C2_LETTERBOX (aspect-preserving + neutral padding + valid crop inverse mapping).
 */
class U2NetPModel(private val context: Context) : FishSegmentationModel {

    override val model: CandidateModel = CandidateModel.MODEL_C_U2NETP

    private var ortEnv: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var currentBackendLabel: String = "UNLOADED"
    private var activeThreadConfig: String = "intraOp=4"
    private var fallbackOccurred: Boolean = false
    private var fallbackReason: String? = null
    private var healthy: Boolean = true

    override val isInitialized: Boolean
        get() = session != null

    override val activeBackendLabel: String
        get() = currentBackendLabel

    override suspend fun initialize(
        backend: InferenceBackend,
        cpuThreads: Int,
        nativeCounter: NativeResourceCounter?
    ): ModelInitOutcome = withContext(Dispatchers.IO) {
        val tStart = SystemClock.elapsedRealtimeNanos()
        if (session != null && healthy) {
            return@withContext ModelInitOutcome(
                initDurationMs = (SystemClock.elapsedRealtimeNanos() - tStart) / 1_000_000.0,
                wasColdStart = false,
                actualBackend = currentBackendLabel,
                fallbackOccurred = fallbackOccurred,
                fallbackReason = fallbackReason
            )
        }

        if (session != null) {
            release(nativeCounter)
        }

        fallbackOccurred = false
        fallbackReason = null

        val env = OrtEnvironment.getEnvironment()
        ortEnv = env
        val modelFile = ensureAssetCopied("models/u2netp.onnx")
        val threads = cpuThreads.coerceIn(1, 8)
        activeThreadConfig = "intraOp=$threads"

        val useNnapi = backend == InferenceBackend.NNAPI
        if (backend == InferenceBackend.GPU) {
            fallbackOccurred = true
            fallbackReason = "ONNX Runtime Android build uses CPU/NNAPI providers; GPU mapped to CPU."
        }

        try {
            val (opts, optsId) = createSessionOptions(threads, enableNnapi = useNnapi, nativeCounter = nativeCounter)
            try {
                currentBackendLabel = if (useNnapi) "ORT_NNAPI" else "ORT_CPU"
                session = env.createSession(modelFile.absolutePath, opts).also {
                    nativeCounter?.onSessionCreated("U2NetP ($currentBackendLabel)")
                }
            } finally {
                closeSessionOptions(opts, optsId, nativeCounter)
            }
        } catch (t: Throwable) {
            if (useNnapi) {
                fallbackOccurred = true
                fallbackReason = "NNAPI failed (${t.message}); fell back to ORT CPU."
                closeSessionOnly(nativeCounter)
                val (cpuOpts, cpuOptsId) = createSessionOptions(threads, enableNnapi = false, nativeCounter = nativeCounter)
                try {
                    currentBackendLabel = "ORT_CPU_FALLBACK"
                    session = env.createSession(modelFile.absolutePath, cpuOpts).also {
                        nativeCounter?.onSessionCreated("U2NetP fallback CPU")
                    }
                } finally {
                    closeSessionOptions(cpuOpts, cpuOptsId, nativeCounter)
                }
            } else {
                closeSessionOnly(nativeCounter)
                throw t
            }
        }

        healthy = session != null
        val elapsedMs = (SystemClock.elapsedRealtimeNanos() - tStart) / 1_000_000.0
        ModelInitOutcome(
            initDurationMs = elapsedMs,
            wasColdStart = true,
            actualBackend = currentBackendLabel,
            fallbackOccurred = fallbackOccurred,
            fallbackReason = fallbackReason
        )
    }

    private fun createSessionOptions(
        threads: Int,
        enableNnapi: Boolean,
        nativeCounter: NativeResourceCounter?
    ): Pair<OrtSession.SessionOptions, String?> {
        val id = nativeCounter?.onSessionOptionsCreated("U2NetP SessionOptions(threads=$threads, nnapi=$enableNnapi)")
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            if (enableNnapi) {
                addNnapi()
            }
        }
        return opts to id
    }

    private fun closeSessionOptions(
        opts: OrtSession.SessionOptions?,
        optsId: String?,
        nativeCounter: NativeResourceCounter?
    ) {
        if (opts == null) return
        try {
            opts.close()
            nativeCounter?.onSessionOptionsClosed(optsId)
        } catch (_: Throwable) {
        }
    }

    override suspend fun segment(request: SegmentationRequest): RawSegmentationResult =
        withContext(Dispatchers.Default) {
            val env = ortEnv ?: error("U2-NetP ORT environment unavailable")
            val activeSession = session ?: error("U2-NetP session not initialized")

            val tracker = request.bitmapTracker
            val counter = request.nativeCounter
            val src = request.imageBitmap
            check(!src.isRecycled) { "Caller imageBitmap recycled before U2NetP segment()" }
            tracker?.record(
                stage = "MODEL_C_PRE",
                owner = "Caller(LoadedImageInput)",
                bitmap = src,
                recycledBefore = src.isRecycled,
                action = "VERIFY_CALLER_BITMAP_INTACT",
                note = "U2NetP input verified"
            )

            val geomMode = if (request.roiGeometryMode == RoiGeometryMode.NA) {
                RoiGeometryMode.C1_STRETCH
            } else {
                request.roiGeometryMode
            }

            val inputSize = 320
            val tPreStart = SystemClock.elapsedRealtimeNanos()

            val origW = src.width
            val origH = src.height
            val roi = request.detectorResult.expandedRoiNorm
            val plan = LetterboxRoiTransform.computePlan(
                origWidth = origW,
                origHeight = origH,
                roiLeftNorm = roi.left,
                roiTopNorm = roi.top,
                roiRightNorm = roi.right,
                roiBottomNorm = roi.bottom,
                modelInputSize = inputSize
            )

            val rx = plan.roiPxLeft
            val ry = plan.roiPxTop
            val rw = plan.roiPxWidth
            val rh = plan.roiPxHeight

            val pixels = IntArray(inputSize * inputSize)
            val padLeft = plan.padLeft
            val padTop = plan.padTop
            val validW = plan.validWidth
            val validH = plan.validHeight

            var cropped: Bitmap? = null
            var scaledOrResized: Bitmap? = null
            var letterboxBmp: Bitmap? = null

            try {
                cropped = Bitmap.createBitmap(src, rx, ry, rw, rh)
                if (cropped !== src) {
                    counter?.onTempBitmapCreated(cropped, "U2NetP ROI crop ${rw}x${rh}")
                    tracker?.record(
                        stage = "MODEL_C_PRE",
                        owner = "U2NetPModel",
                        bitmap = cropped,
                        recycledBefore = false,
                        action = "CREATE_ROI_CROP_BITMAP",
                        note = "${rw}x${rh}"
                    )
                }

                if (geomMode == RoiGeometryMode.C2_LETTERBOX) {
                    scaledOrResized = Bitmap.createScaledBitmap(cropped, validW, validH, true)
                    if (scaledOrResized !== cropped && scaledOrResized !== src) {
                        counter?.onTempBitmapCreated(scaledOrResized, "U2NetP letterbox scaled ${validW}x${validH}")
                    }
                    letterboxBmp = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
                    counter?.onTempBitmapCreated(letterboxBmp, "U2NetP letterbox canvas 320x320")
                    tracker?.record(
                        stage = "MODEL_C_PRE",
                        owner = "U2NetPModel",
                        bitmap = letterboxBmp,
                        recycledBefore = false,
                        action = "CREATE_LETTERBOX_320_CANVAS",
                        note = "valid=${validW}x${validH}, pad=($padLeft,$padTop)"
                    )
                    val canvas = Canvas(letterboxBmp)
                    // Neutral ImageNet-mean RGB fill so normalized border padding maps to ~0.0
                    canvas.drawColor(Color.rgb(124, 116, 104))
                    canvas.drawBitmap(scaledOrResized, padLeft.toFloat(), padTop.toFloat(), null)
                    letterboxBmp.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
                } else {
                    scaledOrResized = Bitmap.createScaledBitmap(cropped, inputSize, inputSize, true)
                    if (scaledOrResized !== cropped && scaledOrResized !== src) {
                        counter?.onTempBitmapCreated(scaledOrResized, "U2NetP stretch 320x320")
                    }
                    scaledOrResized.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
                }
            } finally {
                counter?.safeRecycleTempBitmap(letterboxBmp, src, tracker, "MODEL_C_PRE", "U2NetPModel")
                    ?: run { if (letterboxBmp != null && letterboxBmp !== src && !letterboxBmp.isRecycled) letterboxBmp.recycle() }
                if (scaledOrResized !== cropped) {
                    counter?.safeRecycleTempBitmap(scaledOrResized, src, tracker, "MODEL_C_PRE", "U2NetPModel")
                        ?: run { if (scaledOrResized != null && scaledOrResized !== src && !scaledOrResized.isRecycled) scaledOrResized.recycle() }
                }
                counter?.safeRecycleTempBitmap(cropped, src, tracker, "MODEL_C_PRE", "U2NetPModel")
                    ?: run { if (cropped != null && cropped !== src && !cropped.isRecycled) cropped.recycle() }
            }

            // RGB [0..1], ImageNet mean/std normalization, NCHW [1, 3, 320, 320]
            val planeSize = inputSize * inputSize
            val inputArr = FloatArray(3 * planeSize)
            val meanR = 0.485f
            val meanG = 0.456f
            val meanB = 0.406f
            val stdR = 0.229f
            val stdG = 0.224f
            val stdB = 0.225f

            for (i in 0 until planeSize) {
                val c = pixels[i]
                inputArr[i] = ((Color.red(c) / 255f) - meanR) / stdR
                inputArr[planeSize + i] = ((Color.green(c) / 255f) - meanG) / stdG
                inputArr[2 * planeSize + i] = ((Color.blue(c) / 255f) - meanB) / stdB
            }

            val inputName = activeSession.inputNames.firstOrNull() ?: "input.1"
            var inputTensor: OnnxTensor? = null
            var inputTensorId: String? = null
            var result: OrtSession.Result? = null
            var resultId: String? = null
            try {
                inputTensor = OnnxTensor.createTensor(
                    env,
                    FloatBuffer.wrap(inputArr),
                    longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
                ).also { inputTensorId = counter?.onTensorCreated("U2NetP inputTensor") }
                val tPreEnd = SystemClock.elapsedRealtimeNanos()

                val tInfStart = SystemClock.elapsedRealtimeNanos()
                result = activeSession.run(mapOf(inputName to inputTensor)).also {
                    resultId = counter?.onResultCreated("U2NetP result")
                }
                val outTensor = result.get(0) as OnnxTensor
                val buf = outTensor.floatBuffer
                val rawOut = FloatArray(buf.remaining())
                buf.get(rawOut)

                var minV = Float.POSITIVE_INFINITY
                var maxV = Float.NEGATIVE_INFINITY
                for (v in rawOut) {
                    if (v < minV) minV = v
                    if (v > maxV) maxV = v
                }
                val isAlreadyProb = minV >= -0.01f && maxV <= 1.01f
                val roiProbs320 = FloatArray(planeSize)
                for (i in 0 until min(planeSize, rawOut.size)) {
                    roiProbs320[i] = if (isAlreadyProb) rawOut[i].coerceIn(0f, 1f) else (1f / (1f + exp(-rawOut[i])))
                }

                // Inverse-map either full 320x320 (C1_STRETCH) or cropped letterbox region (C2_LETTERBOX) back onto full canvas
                val fullCanvas = LetterboxRoiTransform.inverseMapToCanvas(
                    modelProbs = roiProbs320,
                    plan = plan,
                    isLetterbox = geomMode == RoiGeometryMode.C2_LETTERBOX
                )
                val tInfEnd = SystemClock.elapsedRealtimeNanos()

                val resSummary = if (geomMode == RoiGeometryMode.C2_LETTERBOX) {
                    "320×320 C2_LETTERBOX (ROI ${rw}×${rh} -> ${validW}×${validH})"
                } else {
                    "320×320 C1_STRETCH (ROI ${rw}×${rh})"
                }

                RawSegmentationResult(
                    probMaskWidth = plan.canvasWidth,
                    probMaskHeight = plan.canvasHeight,
                    probabilities = fullCanvas,
                    actualBackend = currentBackendLabel,
                    fallbackOccurred = fallbackOccurred,
                    fallbackReason = fallbackReason,
                    threadConfig = activeThreadConfig,
                    modelInputResolution = resSummary,
                    segmentPreprocessMs = (tPreEnd - tPreStart) / 1_000_000.0,
                    segmentInferenceMs = (tInfEnd - tInfStart) / 1_000_000.0,
                    roiGeometryMode = geomMode
                )
            } catch (t: Throwable) {
                healthy = false
                throw t
            } finally {
                result?.let {
                    try {
                        it.close()
                        counter?.onResultClosed(resultId)
                    } catch (_: Throwable) {
                    }
                }
                inputTensor?.let {
                    try {
                        it.close()
                        counter?.onTensorClosed(inputTensorId)
                    } catch (_: Throwable) {
                    }
                }
            }
        }

    override suspend fun release(nativeCounter: NativeResourceCounter?): Double = withContext(Dispatchers.IO) {
        val tStart = SystemClock.elapsedRealtimeNanos()
        nativeCounter?.releaseCalled?.set(true)
        closeSessionOnly(nativeCounter)
        currentBackendLabel = "UNLOADED"
        healthy = true
        nativeCounter?.releaseSuccess?.set(session == null)
        (SystemClock.elapsedRealtimeNanos() - tStart) / 1_000_000.0
    }

    private fun closeSessionOnly(nativeCounter: NativeResourceCounter?) {
        var closedCount = 0
        session?.let {
            try {
                it.close()
                closedCount++
            } catch (_: Throwable) {
            }
        }
        if (closedCount > 0) {
            nativeCounter?.onAllModelSessionsClosed(closedCount, "U2NetP session closed")
        }
        session = null
    }

    override fun isNativeResourceNull(): Boolean = session == null

    override fun verifyHealthAfterError(): Boolean = healthy && isInitialized

    private fun ensureAssetCopied(assetPath: String): File {
        val outFile = File(context.filesDir, assetPath)
        outFile.parentFile?.mkdirs()
        if (!outFile.exists() || outFile.length() == 0L) {
            context.assets.open(assetPath).use { input ->
                outFile.outputStream().use { output ->
                    input.copyTo(output)
                }
            }
        }
        return outFile
    }
}
