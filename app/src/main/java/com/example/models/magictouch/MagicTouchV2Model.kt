package com.example.models.magictouch

import android.content.Context
import android.os.SystemClock
import com.example.benchmark.core.CandidateModel
import com.example.benchmark.core.FishSegmentationModel
import com.example.benchmark.core.InferenceBackend
import com.example.benchmark.core.ModelInitOutcome
import com.example.benchmark.core.RawSegmentationResult
import com.example.benchmark.core.SegmentationRequest
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.ByteBufferExtractor
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.components.containers.NormalizedKeypoint
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.interactivesegmenter.InteractiveSegmenter
import com.google.mediapipe.tasks.vision.interactivesegmenter.InteractiveSegmenterOptions
import com.google.mediapipe.tasks.vision.interactivesegmenter.Stroke
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.nio.ByteOrder

class MagicTouchV2Model(private val context: Context) : FishSegmentationModel {

    override val model: CandidateModel = CandidateModel.MODEL_A_MAGICTOUCH

    private var segmenter: InteractiveSegmenter? = null
    private var currentBackendLabel: String = "UNLOADED"
    private var fallbackOccurred: Boolean = false
    private var fallbackReason: String? = null

    override val isInitialized: Boolean
        get() = segmenter != null

    override val activeBackendLabel: String
        get() = currentBackendLabel

    override suspend fun initialize(backend: InferenceBackend, cpuThreads: Int): ModelInitOutcome =
        withContext(Dispatchers.Default) {
            val tStart = SystemClock.elapsedRealtimeNanos()
            if (segmenter != null) {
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

            val desiredDelegate = when (backend) {
                InferenceBackend.GPU -> Delegate.GPU
                InferenceBackend.NNAPI -> {
                    fallbackOccurred = true
                    fallbackReason = "MediaPipe InteractiveSegmenter V2 does not support NNAPI; using CPU delegate."
                    Delegate.CPU
                }
                InferenceBackend.CPU -> Delegate.CPU
            }

            segmenter = try {
                val baseOptions = BaseOptions.builder()
                    .setModelAssetPath("models/magic_touch_v2_int8.task")
                    .setDelegate(desiredDelegate)
                    .build()
                val options = InteractiveSegmenterOptions.builder()
                    .setBaseOptions(baseOptions)
                    .build()
                currentBackendLabel = if (desiredDelegate == Delegate.GPU) "MediaPipe_GPU" else "MediaPipe_CPU"
                InteractiveSegmenter.createFromOptions(context, options)
            } catch (t: Throwable) {
                if (desiredDelegate == Delegate.GPU) {
                    fallbackOccurred = true
                    fallbackReason = "GPU delegate unavailable (${t.message}); fell back to CPU delegate."
                    val cpuBase = BaseOptions.builder()
                        .setModelAssetPath("models/magic_touch_v2_int8.task")
                        .setDelegate(Delegate.CPU)
                        .build()
                    val cpuOpts = InteractiveSegmenterOptions.builder()
                        .setBaseOptions(cpuBase)
                        .build()
                    currentBackendLabel = "MediaPipe_CPU_FALLBACK"
                    InteractiveSegmenter.createFromOptions(context, cpuOpts)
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

    override suspend fun segment(request: SegmentationRequest): RawSegmentationResult =
        withContext(Dispatchers.Default) {
            val active = segmenter ?: error("MagicTouch V2 is not initialized")

            val tPreStart = SystemClock.elapsedRealtimeNanos()
            val mpImage: MPImage = BitmapImageBuilder(request.imageBitmap).build()
            val px = request.detectorResult.promptPointNorm.first.coerceIn(0.01f, 0.99f)
            val py = request.detectorResult.promptPointNorm.second.coerceIn(0.01f, 0.99f)
            val stroke = Stroke.builder()
                .setBrushMode(Stroke.BrushMode.POSITIVE)
                .setPoints(listOf(NormalizedKeypoint.create(px, py)))
                .setCompleted(true)
                .build()
            val tPreEnd = SystemClock.elapsedRealtimeNanos()

            val tInfStart = SystemClock.elapsedRealtimeNanos()
            var maskImage: MPImage? = null
            try {
                // Always run fresh setImage + segment without reusing previous embeddings/masks
                active.setImage(mpImage)
                maskImage = active.segment(listOf(stroke))

                val maskW = maskImage.width
                val maskH = maskImage.height
                val rawBuf = ByteBufferExtractor.extract(maskImage)
                rawBuf.order(ByteOrder.nativeOrder())
                rawBuf.rewind()
                val floatBuf = rawBuf.asFloatBuffer()
                val total = maskW * maskH
                val probs = FloatArray(total)
                val available = floatBuf.remaining()
                if (available >= total) {
                    val temp = FloatArray(available)
                    floatBuf.get(temp)
                    if (available == total) {
                        for (i in 0 until total) {
                            probs[i] = temp[i].coerceIn(0f, 1f)
                        }
                    } else {
                        // Interleaved multi-channel confidence: take foreground channel or max
                        val channels = (available / total).coerceAtLeast(1)
                        val targetCh = if (channels >= 2) 1 else 0
                        for (i in 0 until total) {
                            probs[i] = temp[i * channels + targetCh].coerceIn(0f, 1f)
                        }
                    }
                }
                val tInfEnd = SystemClock.elapsedRealtimeNanos()

                RawSegmentationResult(
                    probMaskWidth = maskW,
                    probMaskHeight = maskH,
                    probabilities = probs,
                    actualBackend = currentBackendLabel,
                    fallbackOccurred = fallbackOccurred,
                    fallbackReason = fallbackReason,
                    threadConfig = "MediaPipe_Default",
                    modelInputResolution = "${maskW}×${maskH} (MagicTouch V2 INT8)",
                    segmentPreprocessMs = (tPreEnd - tPreStart) / 1_000_000.0,
                    segmentInferenceMs = (tInfEnd - tInfStart) / 1_000_000.0
                )
            } finally {
                try {
                    maskImage?.close()
                } catch (_: Throwable) {
                }
                try {
                    mpImage.close()
                } catch (_: Throwable) {
                }
            }
        }

    override suspend fun release(): Double = withContext(Dispatchers.Default) {
        val tStart = SystemClock.elapsedRealtimeNanos()
        try {
            segmenter?.close()
        } catch (_: Throwable) {
        } finally {
            segmenter = null
            currentBackendLabel = "UNLOADED"
        }
        (SystemClock.elapsedRealtimeNanos() - tStart) / 1_000_000.0
    }
}
