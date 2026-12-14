package com.example.models.u2netp

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.os.SystemClock
import com.example.benchmark.core.CandidateModel
import com.example.benchmark.core.FishSegmentationModel
import com.example.benchmark.core.InferenceBackend
import com.example.benchmark.core.ModelInitOutcome
import com.example.benchmark.core.RawSegmentationResult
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
 * Model C: U²-NetP (Salient Object Detection, 320x320) operating inside expanded Fish Detector ROI
 * so fish head, tail, and fins are preserved without cropping losses.
 */
class U2NetPModel(private val context: Context) : FishSegmentationModel {

    override val model: CandidateModel = CandidateModel.MODEL_C_U2NETP

    private var ortEnv: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var currentBackendLabel: String = "UNLOADED"
    private var activeThreadConfig: String = "intraOp=4"
    private var fallbackOccurred: Boolean = false
    private var fallbackReason: String? = null

    override val isInitialized: Boolean
        get() = session != null

    override val activeBackendLabel: String
        get() = currentBackendLabel

    override suspend fun initialize(backend: InferenceBackend, cpuThreads: Int): ModelInitOutcome =
        withContext(Dispatchers.IO) {
            val tStart = SystemClock.elapsedRealtimeNanos()
            if (session != null) {
                return@withContext ModelInitOutcome(
                    initDurationMs = (SystemClock.elapsedRealtimeNanos() - tStart) / 1_000_000.0,
                    wasColdStart = false,
                    actualBackend = currentBackendLabel,
                    fallbackOccurred = fallbackOccurred,
                    fallbackReason = fallbackReason
                )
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
                val opts = createSessionOptions(threads, enableNnapi = useNnapi)
                currentBackendLabel = if (useNnapi) "ORT_NNAPI" else "ORT_CPU"
                session = env.createSession(modelFile.absolutePath, opts)
            } catch (t: Throwable) {
                if (useNnapi) {
                    fallbackOccurred = true
                    fallbackReason = "NNAPI failed (${t.message}); fell back to ORT CPU."
                    session?.close()
                    val cpuOpts = createSessionOptions(threads, enableNnapi = false)
                    currentBackendLabel = "ORT_CPU_FALLBACK"
                    session = env.createSession(modelFile.absolutePath, cpuOpts)
                } else {
                    throw t
                }
            }

            val elapsedMs = (SystemClock.elapsedRealtimeNanos() - tStart) / 1_000_000.0
            ModelInitOutcome(
                initDurationMs = elapsedMs,
                wasColdStart = true,
                actualBackend = currentBackendLabel,
                fallbackOccurred = fallbackOccurred,
                fallbackReason = fallbackReason
            )
        }

    private fun createSessionOptions(threads: Int, enableNnapi: Boolean): OrtSession.SessionOptions {
        return OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            if (enableNnapi) {
                addNnapi()
            }
        }
    }

    override suspend fun segment(request: SegmentationRequest): RawSegmentationResult =
        withContext(Dispatchers.Default) {
            val env = ortEnv ?: error("U2-NetP ORT environment unavailable")
            val activeSession = session ?: error("U2-NetP session not initialized")

            val inputSize = 320
            val tPreStart = SystemClock.elapsedRealtimeNanos()

            val src = request.imageBitmap
            val origW = src.width
            val origH = src.height
            val roi = request.detectorResult.expandedRoiNorm

            val rx = (roi.left * origW).toInt().coerceIn(0, origW - 2)
            val ry = (roi.top * origH).toInt().coerceIn(0, origH - 2)
            val rw = ((roi.right * origW).roundToInt() - rx).coerceIn(2, origW - rx)
            val rh = ((roi.bottom * origH).roundToInt() - ry).coerceIn(2, origH - ry)

            val cropped = Bitmap.createBitmap(src, rx, ry, rw, rh)
            val resized = Bitmap.createScaledBitmap(cropped, inputSize, inputSize, true)
            if (cropped != src) cropped.recycle()

            val pixels = IntArray(inputSize * inputSize)
            resized.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)
            if (resized != src) resized.recycle()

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
            val inputTensor = OnnxTensor.createTensor(
                env,
                FloatBuffer.wrap(inputArr),
                longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())
            )
            val tPreEnd = SystemClock.elapsedRealtimeNanos()

            var result: OrtSession.Result? = null
            try {
                val tInfStart = SystemClock.elapsedRealtimeNanos()
                result = activeSession.run(mapOf(inputName to inputTensor))
                val outTensor = result.get(0) as OnnxTensor
                val buf = outTensor.floatBuffer
                val rawOut = FloatArray(buf.remaining())
                buf.get(rawOut)

                // Normalize output saliency map safely (handles already-sigmoided or logit output)
                var minV = Float.POSITIVE_INFINITY
                var maxV = Float.NEGATIVE_INFINITY
                for (v in rawOut) {
                    if (v < minV) minV = v
                    if (v > maxV) maxV = v
                }
                val isAlreadyProb = minV >= -0.01f && maxV <= 1.01f
                val roiProbs = FloatArray(planeSize)
                for (i in 0 until min(planeSize, rawOut.size)) {
                    val p = if (isAlreadyProb) rawOut[i].coerceIn(0f, 1f) else (1f / (1f + exp(-rawOut[i])))
                    roiProbs[i] = p
                }

                // Place ROI mask back into full-image normalized canvas (max 512px) for faithful coordinate recovery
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

                for (y in 0 until dstRoiH) {
                    val sy = ((y + 0.5f) * inputSize / dstRoiH - 0.5f).coerceIn(0f, (inputSize - 1).toFloat())
                    val sy0 = sy.toInt()
                    val sy1 = min(sy0 + 1, inputSize - 1)
                    val wy = sy - sy0
                    val dstRow = (dstY0 + y) * canvasW
                    for (x in 0 until dstRoiW) {
                        val sx = ((x + 0.5f) * inputSize / dstRoiW - 0.5f).coerceIn(0f, (inputSize - 1).toFloat())
                        val sx0 = sx.toInt()
                        val sx1 = min(sx0 + 1, inputSize - 1)
                        val wx = sx - sx0
                        val v00 = roiProbs[sy0 * inputSize + sx0]
                        val v10 = roiProbs[sy0 * inputSize + sx1]
                        val v01 = roiProbs[sy1 * inputSize + sx0]
                        val v11 = roiProbs[sy1 * inputSize + sx1]
                        val top = v00 + (v10 - v00) * wx
                        val bot = v01 + (v11 - v01) * wx
                        fullCanvas[dstRow + dstX0 + x] = top + (bot - top) * wy
                    }
                }
                val tInfEnd = SystemClock.elapsedRealtimeNanos()

                RawSegmentationResult(
                    probMaskWidth = canvasW,
                    probMaskHeight = canvasH,
                    probabilities = fullCanvas,
                    actualBackend = currentBackendLabel,
                    fallbackOccurred = fallbackOccurred,
                    fallbackReason = fallbackReason,
                    threadConfig = activeThreadConfig,
                    modelInputResolution = "320×320 ROI (${rw}×${rh}px)",
                    segmentPreprocessMs = (tPreEnd - tPreStart) / 1_000_000.0,
                    segmentInferenceMs = (tInfEnd - tInfStart) / 1_000_000.0
                )
            } finally {
                try { result?.close() } catch (_: Throwable) {}
                try { inputTensor.close() } catch (_: Throwable) {}
            }
        }

    override suspend fun release(): Double = withContext(Dispatchers.IO) {
        val tStart = SystemClock.elapsedRealtimeNanos()
        try {
            session?.close()
        } catch (_: Throwable) {
        } finally {
            session = null
            currentBackendLabel = "UNLOADED"
        }
        (SystemClock.elapsedRealtimeNanos() - tStart) / 1_000_000.0
    }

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
