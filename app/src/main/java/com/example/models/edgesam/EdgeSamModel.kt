package com.example.models.edgesam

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
import com.example.benchmark.core.NativeResourceCounter
import com.example.benchmark.core.RawSegmentationResult
import com.example.benchmark.core.SegmentationRequest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.roundToInt

class EdgeSamModel(private val context: Context) : FishSegmentationModel {

    override val model: CandidateModel = CandidateModel.MODEL_B_EDGESAM

    private var ortEnv: OrtEnvironment? = null
    private var encoderSession: OrtSession? = null
    private var decoderSession: OrtSession? = null
    private var currentBackendLabel: String = "UNLOADED"
    private var activeThreadConfig: String = "intraOp=4"
    private var fallbackOccurred: Boolean = false
    private var fallbackReason: String? = null
    private var healthy: Boolean = true

    override val isInitialized: Boolean
        get() = encoderSession != null && decoderSession != null

    override val activeBackendLabel: String
        get() = currentBackendLabel

    override suspend fun initialize(
        backend: InferenceBackend,
        cpuThreads: Int,
        nativeCounter: NativeResourceCounter?
    ): ModelInitOutcome = withContext(Dispatchers.IO) {
        val tStart = SystemClock.elapsedRealtimeNanos()
        if (encoderSession != null && decoderSession != null && healthy) {
            return@withContext ModelInitOutcome(
                initDurationMs = (SystemClock.elapsedRealtimeNanos() - tStart) / 1_000_000.0,
                wasColdStart = false,
                actualBackend = currentBackendLabel,
                fallbackOccurred = fallbackOccurred,
                fallbackReason = fallbackReason
            )
        }

        if (encoderSession != null || decoderSession != null) {
            release(nativeCounter)
        }

        fallbackOccurred = false
        fallbackReason = null

        val env = OrtEnvironment.getEnvironment()
        ortEnv = env
        val encFile = ensureAssetCopied("models/edge_sam_3x_encoder.onnx")
        val decFile = ensureAssetCopied("models/edge_sam_3x_decoder.onnx")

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
                encoderSession = env.createSession(encFile.absolutePath, opts).also {
                    nativeCounter?.onSessionCreated("EdgeSAM encoder ($currentBackendLabel)")
                }
                decoderSession = env.createSession(decFile.absolutePath, opts).also {
                    nativeCounter?.onSessionCreated("EdgeSAM decoder ($currentBackendLabel)")
                }
            } finally {
                closeSessionOptions(opts, optsId, nativeCounter)
            }
        } catch (t: Throwable) {
            if (useNnapi) {
                fallbackOccurred = true
                fallbackReason = "NNAPI execution failed (${t.message}); fell back to ORT CPU."
                closeSessionsOnly(nativeCounter)
                val (cpuOpts, cpuOptsId) = createSessionOptions(threads, enableNnapi = false, nativeCounter = nativeCounter)
                try {
                    currentBackendLabel = "ORT_CPU_FALLBACK"
                    encoderSession = env.createSession(encFile.absolutePath, cpuOpts).also {
                        nativeCounter?.onSessionCreated("EdgeSAM encoder fallback CPU")
                    }
                    decoderSession = env.createSession(decFile.absolutePath, cpuOpts).also {
                        nativeCounter?.onSessionCreated("EdgeSAM decoder fallback CPU")
                    }
                } finally {
                    closeSessionOptions(cpuOpts, cpuOptsId, nativeCounter)
                }
            } else {
                closeSessionsOnly(nativeCounter)
                throw t
            }
        }

        healthy = encoderSession != null && decoderSession != null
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
        val id = nativeCounter?.onSessionOptionsCreated("EdgeSAM SessionOptions(threads=$threads, nnapi=$enableNnapi)")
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
            val env = ortEnv ?: error("EdgeSAM ORT environment unavailable")
            val enc = encoderSession ?: error("EdgeSAM encoder not initialized")
            val dec = decoderSession ?: error("EdgeSAM decoder not initialized")

            val tracker = request.bitmapTracker
            val counter = request.nativeCounter
            val src = request.imageBitmap
            check(!src.isRecycled) { "Caller imageBitmap recycled before EdgeSAM segment()" }
            tracker?.record(
                stage = "MODEL_B_PRE",
                owner = "Caller(LoadedImageInput)",
                bitmap = src,
                recycledBefore = src.isRecycled,
                action = "VERIFY_CALLER_BITMAP_INTACT",
                note = "EdgeSAM input verified"
            )

            val targetSize = 1024
            val tPreStart = SystemClock.elapsedRealtimeNanos()

            val origW = src.width
            val origH = src.height
            val scale = targetSize.toFloat() / max(origW, origH).toFloat()
            val newW = (origW * scale).roundToInt().coerceIn(1, targetSize)
            val newH = (origH * scale).roundToInt().coerceIn(1, targetSize)

            val pixels = IntArray(newW * newH)
            val resized = Bitmap.createScaledBitmap(src, newW, newH, true)
            if (resized !== src) {
                counter?.onTempBitmapCreated(resized, "EdgeSAM scaled ${newW}x${newH}")
                tracker?.record(
                    stage = "MODEL_B_PRE",
                    owner = "EdgeSamModel",
                    bitmap = resized,
                    recycledBefore = false,
                    action = "CREATE_SCALED_BITMAP",
                    note = "${newW}x${newH}"
                )
            }
            try {
                resized.getPixels(pixels, 0, newW, 0, 0, newW, newH)
            } finally {
                counter?.safeRecycleTempBitmap(
                    bmp = resized,
                    callerOwned = src,
                    tracker = tracker,
                    stage = "MODEL_B_PRE",
                    owner = "EdgeSamModel"
                ) ?: run {
                    if (resized !== src && !resized.isRecycled) resized.recycle()
                }
            }

            // NCHW [1, 3, 1024, 1024], normalized with SAM mean/std then zero-padded on bottom-right
            val planeSize = targetSize * targetSize
            val imgArray = FloatArray(3 * planeSize)
            val meanR = 123.675f
            val meanG = 116.28f
            val meanB = 103.53f
            val stdR = 58.395f
            val stdG = 57.12f
            val stdB = 57.375f

            for (y in 0 until newH) {
                val srcRow = y * newW
                val dstRow = y * targetSize
                for (x in 0 until newW) {
                    val c = pixels[srcRow + x]
                    val idx = dstRow + x
                    imgArray[idx] = (Color.red(c) - meanR) / stdR
                    imgArray[planeSize + idx] = (Color.green(c) - meanG) / stdG
                    imgArray[2 * planeSize + idx] = (Color.blue(c) - meanB) / stdB
                }
            }

            val encInputName = enc.inputNames.firstOrNull() ?: "image"
            var encInputTensor: OnnxTensor? = null
            var encInputTensorId: String? = null
            var encResult: OrtSession.Result? = null
            var encResultId: String? = null
            var embTensor: OnnxTensor? = null
            var embTensorId: String? = null
            var coordsTensor: OnnxTensor? = null
            var coordsTensorId: String? = null
            var labelsTensor: OnnxTensor? = null
            var labelsTensorId: String? = null
            var decResult: OrtSession.Result? = null
            var decResultId: String? = null

            try {
                encInputTensor = OnnxTensor.createTensor(
                    env,
                    FloatBuffer.wrap(imgArray),
                    longArrayOf(1, 3, targetSize.toLong(), targetSize.toLong())
                ).also { encInputTensorId = counter?.onTensorCreated("EdgeSAM encInputTensor") }
                val tPreEnd = SystemClock.elapsedRealtimeNanos()

                // 1. Encoder execution
                val tEncExecStart = SystemClock.elapsedRealtimeNanos()
                encResult = enc.run(mapOf(encInputName to encInputTensor)).also {
                    encResultId = counter?.onResultCreated("EdgeSAM encResult")
                }
                val tEncExecEnd = SystemClock.elapsedRealtimeNanos()

                // 2. Encoder output read
                val embValue = encResult.get(0) as OnnxTensor
                val embShape = embValue.info.shape
                val embBuf = embValue.floatBuffer
                val embCopy = FloatArray(embBuf.remaining())
                embBuf.get(embCopy)
                val tEncReadEnd = SystemClock.elapsedRealtimeNanos()

                // Close encoder result & input immediately before decoder phase to reduce simultaneous native peak
                try {
                    encResult.close()
                    counter?.onResultClosed(encResultId)
                    encResult = null
                    encResultId = null
                } catch (_: Throwable) {
                }
                try {
                    encInputTensor.close()
                    counter?.onTensorClosed(encInputTensorId)
                    encInputTensor = null
                    encInputTensorId = null
                } catch (_: Throwable) {
                }

                // Prepare bounding box + center positive point in 1024x1024 scaled space
                val box = request.detectorResult.boundingBoxNorm
                val pt = request.detectorResult.promptPointNorm
                val coords = floatArrayOf(
                    box.left * newW, box.top * newH,
                    box.right * newW, box.bottom * newH,
                    pt.first * newW, pt.second * newH
                )
                val labels = floatArrayOf(2f, 3f, 1f)

                embTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(embCopy), embShape).also {
                    embTensorId = counter?.onTensorCreated("EdgeSAM embTensor")
                }
                coordsTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(coords), longArrayOf(1, 3, 2)).also {
                    coordsTensorId = counter?.onTensorCreated("EdgeSAM coordsTensor")
                }
                labelsTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(labels), longArrayOf(1, 3)).also {
                    labelsTensorId = counter?.onTensorCreated("EdgeSAM labelsTensor")
                }

                // 3. Decoder execution
                val tDecExecStart = SystemClock.elapsedRealtimeNanos()
                decResult = dec.run(
                    mapOf(
                        "image_embeddings" to embTensor,
                        "point_coords" to coordsTensor,
                        "point_labels" to labelsTensor
                    )
                ).also { decResultId = counter?.onResultCreated("EdgeSAM decResult") }
                val tDecExecEnd = SystemClock.elapsedRealtimeNanos()

                // 4. Decoder output read: scores [1, M], masks [1, M, mh, mw]
                val scoresTensor = decResult.get("scores").orElse(decResult.get(0)) as OnnxTensor
                val masksTensor = decResult.get("masks").orElse(decResult.get(1)) as OnnxTensor

                val scoresBuf = scoresTensor.floatBuffer
                val scoresArr = FloatArray(scoresBuf.remaining())
                scoresBuf.get(scoresArr)

                var bestIdx = 0
                var bestScore = Float.NEGATIVE_INFINITY
                for (i in scoresArr.indices) {
                    if (scoresArr[i] > bestScore) {
                        bestScore = scoresArr[i]
                        bestIdx = i
                    }
                }

                val maskShape = masksTensor.info.shape
                val mh = maskShape[maskShape.size - 2].toInt()
                val mw = maskShape[maskShape.size - 1].toInt()
                val masksBuf = masksTensor.floatBuffer
                val allMasks = FloatArray(masksBuf.remaining())
                masksBuf.get(allMasks)

                val validMaskW = ((newW.toFloat() / targetSize) * mw).roundToInt().coerceIn(1, mw)
                val validMaskH = ((newH.toFloat() / targetSize) * mh).roundToInt().coerceIn(1, mh)
                val offset = bestIdx * mh * mw
                val croppedProbs = FloatArray(validMaskW * validMaskH)
                for (y in 0 until validMaskH) {
                    val srcRow = offset + y * mw
                    val dstRow = y * validMaskW
                    for (x in 0 until validMaskW) {
                        val logit = allMasks[srcRow + x]
                        croppedProbs[dstRow + x] = (1.0f / (1.0f + exp(-logit)))
                    }
                }
                val tDecReadEnd = SystemClock.elapsedRealtimeNanos()

                val encExecMs = (tEncExecEnd - tEncExecStart) / 1_000_000.0
                val encReadMs = (tEncReadEnd - tEncExecEnd) / 1_000_000.0
                val decExecMs = (tDecExecEnd - tDecExecStart) / 1_000_000.0
                val decReadMs = (tDecReadEnd - tDecExecEnd) / 1_000_000.0

                RawSegmentationResult(
                    probMaskWidth = validMaskW,
                    probMaskHeight = validMaskH,
                    probabilities = croppedProbs,
                    actualBackend = currentBackendLabel,
                    fallbackOccurred = fallbackOccurred,
                    fallbackReason = fallbackReason,
                    threadConfig = activeThreadConfig,
                    modelInputResolution = "1024×1024 (valid ${newW}×${newH})",
                    segmentPreprocessMs = (tPreEnd - tPreStart) / 1_000_000.0,
                    segmentInferenceMs = encExecMs + encReadMs + decExecMs + decReadMs,
                    encoderExecMs = encExecMs,
                    encoderOutputReadMs = encReadMs,
                    decoderExecMs = decExecMs,
                    decoderOutputReadMs = decReadMs
                )
            } catch (t: Throwable) {
                healthy = false
                throw t
            } finally {
                decResult?.let {
                    try {
                        it.close()
                        counter?.onResultClosed(decResultId)
                    } catch (_: Throwable) {
                    }
                }
                labelsTensor?.let {
                    try {
                        it.close()
                        counter?.onTensorClosed(labelsTensorId)
                    } catch (_: Throwable) {
                    }
                }
                coordsTensor?.let {
                    try {
                        it.close()
                        counter?.onTensorClosed(coordsTensorId)
                    } catch (_: Throwable) {
                    }
                }
                embTensor?.let {
                    try {
                        it.close()
                        counter?.onTensorClosed(embTensorId)
                    } catch (_: Throwable) {
                    }
                }
                encResult?.let {
                    try {
                        it.close()
                        counter?.onResultClosed(encResultId)
                    } catch (_: Throwable) {
                    }
                }
                encInputTensor?.let {
                    try {
                        it.close()
                        counter?.onTensorClosed(encInputTensorId)
                    } catch (_: Throwable) {
                    }
                }
            }
        }

    override suspend fun release(nativeCounter: NativeResourceCounter?): Double = withContext(Dispatchers.IO) {
        val tStart = SystemClock.elapsedRealtimeNanos()
        nativeCounter?.releaseCalled?.set(true)
        closeSessionsOnly(nativeCounter)
        currentBackendLabel = "UNLOADED"
        healthy = true
        nativeCounter?.releaseSuccess?.set(encoderSession == null && decoderSession == null)
        (SystemClock.elapsedRealtimeNanos() - tStart) / 1_000_000.0
    }

    private fun closeSessionsOnly(nativeCounter: NativeResourceCounter?) {
        var closedCount = 0
        decoderSession?.let {
            try {
                it.close()
                closedCount++
            } catch (_: Throwable) {
            }
        }
        encoderSession?.let {
            try {
                it.close()
                closedCount++
            } catch (_: Throwable) {
            }
        }
        if (closedCount > 0) {
            nativeCounter?.onAllModelSessionsClosed(closedCount, "EdgeSAM encoder/decoder sessions closed")
        }
        decoderSession = null
        encoderSession = null
    }

    override fun isNativeResourceNull(): Boolean = encoderSession == null && decoderSession == null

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
