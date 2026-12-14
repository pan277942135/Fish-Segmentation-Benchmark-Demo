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
            val opts = createSessionOptions(threads, enableNnapi = useNnapi, nativeCounter = nativeCounter)
            try {
                currentBackendLabel = if (useNnapi) "ORT_NNAPI" else "ORT_CPU"
                session = env.createSession(modelFile.absolutePath, opts).also {
                    nativeCounter?.sessionsCreated?.incrementAndGet()
                }
            } finally {
                closeSessionOptions(opts, nativeCounter)
            }
        } catch (t: Throwable) {
            if (useNnapi) {
                fallbackOccurred = true
                fallbackReason = "NNAPI failed (${t.message}); fell back to ORT CPU."
                closeSessionOnly(nativeCounter)
                val cpuOpts = createSessionOptions(threads, enableNnapi = false, nativeCounter = nativeCounter)
                try {
                    currentBackendLabel = "ORT_CPU_FALLBACK"
                    session = env.createSession(modelFile.absolutePath, cpuOpts).also {
                        nativeCounter?.sessionsCreated?.incrementAndGet()
                    }
                } finally {
                    closeSessionOptions(cpuOpts, nativeCounter)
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
    ): OrtSession.SessionOptions {
        nativeCounter?.sessionOptionsCreated?.incrementAndGet()
        return OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            if (enableNnapi) {
                addNnapi()
            }
        }
    }

    private fun closeSessionOptions(opts: OrtSession.SessionOptions?, nativeCounter: NativeResourceCounter?) {
        if (opts == null) return
        try {
            opts.close()
            nativeCounter?.sessionOptionsClosed?.incrementAndGet()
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

            val rx = (roi.left * origW).toInt().coerceIn(0, origW - 2)
            val ry = (roi.top * origH).toInt().coerceIn(0, origH - 2)
            val rw = ((roi.right * origW).roundToInt() - rx).coerceIn(2, origW - rx)
            val rh = ((roi.bottom * origH).roundToInt() - ry).coerceIn(2, origH - ry)

            val pixels = IntArray(inputSize * inputSize)
            var padLeft = 0
            var padTop = 0
            var validW = inputSize
            var validH = inputSize

            var cropped: Bitmap? = null
            var scaledOrResized: Bitmap? = null
            var letterboxBmp: Bitmap? = null

            try {
                cropped = Bitmap.createBitmap(src, rx, ry, rw, rh)
                if (cropped !== src) {
                    counter?.tempBitmapsCreated?.incrementAndGet()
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
                    val scale = min(inputSize.toFloat() / rw.toFloat(), inputSize.toFloat() / rh.toFloat())
                    validW = (rw * scale).roundToInt().coerceIn(1, inputSize)
                    validH = (rh * scale).roundToInt().coerceIn(1, inputSize)
                    padLeft = (inputSize - validW) / 2
                    padTop = (inputSize - validH) / 2

                    scaledOrResized = Bitmap.createScaledBitmap(cropped, validW, validH, true)
                    if (scaledOrResized !== cropped && scaledOrResized !== src) {
                        counter?.tempBitmapsCreated?.incrementAndGet()
                    }
                    letterboxBmp = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
                    counter?.tempBitmapsCreated?.incrementAndGet()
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
                        counter?.tempBitmapsCreated?.incrementAndGet()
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
            var result: OrtSession.Result? = null
            try {
                inputTensor = OnnxTensor.createTensor(
                    env,
                    FloatBuffer.wrap(inputArr),
                    longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
                ).also { counter?.inputTensorsCreated?.incrementAndGet() }
                val tPreEnd = SystemClock.elapsedRealtimeNanos()

                val tInfStart = SystemClock.elapsedRealtimeNanos()
                result = activeSession.run(mapOf(inputName to inputTensor)).also {
                    counter?.resultObjectsCreated?.incrementAndGet()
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
                val canvasMax = 512f
                val canvasScale = min(1f, canvasMax / max(origW, origH).toFloat())
                val canvasW = (origW * canvasScale).roundToInt().coerceAtLeast(32)
                val canvasH = (origH * canvasScale).roundToInt().coerceAtLeast(32)
                val fullCanvas = FloatArray(canvasW * canvasH)

                val dstX0 = (roi.left * canvasW).roundToInt().coerceIn(0, canvasW - 1)
                val dstY0 = (roi.top * canvasH).roundToInt().coerceIn(0, canvasH - 1)
                val dstX1 = (roi.right * canvasW).roundToInt().coerceIn(dstX0 + 1, canvasW)
                val dstY1 = (roi.bottom * canvasH).roundToInt().coerceIn(dstY0 + 1, canvasH)
                val dstRoiW = (dstX1 - dstX0).coerceAtLeast(1)
                val dstRoiH = (dstY1 - dstY0).coerceAtLeast(1)

                val srcXMin = if (geomMode == RoiGeometryMode.C2_LETTERBOX) padLeft else 0
                val srcYMin = if (geomMode == RoiGeometryMode.C2_LETTERBOX) padTop else 0
                val srcValidW = if (geomMode == RoiGeometryMode.C2_LETTERBOX) validW else inputSize
                val srcValidH = if (geomMode == RoiGeometryMode.C2_LETTERBOX) validH else inputSize

                for (y in 0 until dstRoiH) {
                    val localY = ((y + 0.5f) * srcValidH / dstRoiH - 0.5f).coerceIn(0f, (srcValidH - 1).toFloat())
                    val syAbs = (srcYMin + localY).coerceIn(0f, (inputSize - 1).toFloat())
                    val sy0 = syAbs.toInt()
                    val sy1 = min(sy0 + 1, srcYMin + srcValidH - 1).coerceIn(0, inputSize - 1)
                    val wy = syAbs - sy0
                    val dstRow = (dstY0 + y) * canvasW
                    for (x in 0 until dstRoiW) {
                        val localX = ((x + 0.5f) * srcValidW / dstRoiW - 0.5f).coerceIn(0f, (srcValidW - 1).toFloat())
                        val sxAbs = (srcXMin + localX).coerceIn(0f, (inputSize - 1).toFloat())
                        val sx0 = sxAbs.toInt()
                        val sx1 = min(sx0 + 1, srcXMin + srcValidW - 1).coerceIn(0, inputSize - 1)
                        val wx = sxAbs - sx0
                        val v00 = roiProbs320[sy0 * inputSize + sx0]
                        val v10 = roiProbs320[sy0 * inputSize + sx1]
                        val v01 = roiProbs320[sy1 * inputSize + sx0]
                        val v11 = roiProbs320[sy1 * inputSize + sx1]
                        val top = v00 + (v10 - v00) * wx
                        val bot = v01 + (v11 - v01) * wx
                        fullCanvas[dstRow + dstX0 + x] = top + (bot - top) * wy
                    }
                }
                val tInfEnd = SystemClock.elapsedRealtimeNanos()

                val resSummary = if (geomMode == RoiGeometryMode.C2_LETTERBOX) {
                    "320×320 C2_LETTERBOX (ROI ${rw}×${rh} -> ${validW}×${validH})"
                } else {
                    "320×320 C1_STRETCH (ROI ${rw}×${rh})"
                }

                RawSegmentationResult(
                    probMaskWidth = canvasW,
                    probMaskHeight = canvasH,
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
                        counter?.resultObjectsClosed?.incrementAndGet()
                    } catch (_: Throwable) {
                    }
                }
                inputTensor?.let {
                    try {
                        it.close()
                        counter?.inputTensorsClosed?.incrementAndGet()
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
        session?.let {
            try {
                it.close()
                nativeCounter?.sessionsClosed?.incrementAndGet()
            } catch (_: Throwable) {
            }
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
