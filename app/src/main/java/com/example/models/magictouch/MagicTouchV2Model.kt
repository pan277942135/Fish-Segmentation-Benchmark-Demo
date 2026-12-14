package com.example.models.magictouch

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import com.example.benchmark.core.CandidateModel
import com.example.benchmark.core.FishSegmentationModel
import com.example.benchmark.core.InferenceBackend
import com.example.benchmark.core.ModelInitOutcome
import com.example.benchmark.core.NativeResourceCounter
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

internal data class MagicTouchMaskData(
    val width: Int,
    val height: Int,
    val probabilities: FloatArray,
    val segmentInferenceMs: Double
)

internal interface MagicTouchRunner {
    val isReady: Boolean
    fun initialize(backend: InferenceBackend, fallbackLog: MutableList<String>): String
    fun segmentIsolated(isolatedInputBitmap: Bitmap, promptXNorm: Float, promptYNorm: Float): MagicTouchMaskData
    fun release()
}

private class RealMediaPipeMagicTouchRunner(private val context: Context) : MagicTouchRunner {
    private var segmenter: InteractiveSegmenter? = null

    override val isReady: Boolean
        get() = segmenter != null

    override fun initialize(backend: InferenceBackend, fallbackLog: MutableList<String>): String {
        val desiredDelegate = when (backend) {
            InferenceBackend.GPU -> Delegate.GPU
            InferenceBackend.NNAPI -> {
                fallbackLog.add("MediaPipe InteractiveSegmenter V2 does not support NNAPI; using CPU delegate.")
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
            val label = if (desiredDelegate == Delegate.GPU) "MediaPipe_GPU" else "MediaPipe_CPU"
            segmenter = InteractiveSegmenter.createFromOptions(context, options)
            return label
        } catch (t: Throwable) {
            if (desiredDelegate == Delegate.GPU) {
                fallbackLog.add("GPU delegate unavailable (${t.message}); fell back to CPU delegate.")
                val cpuBase = BaseOptions.builder()
                    .setModelAssetPath("models/magic_touch_v2_int8.task")
                    .setDelegate(Delegate.CPU)
                    .build()
                val cpuOpts = InteractiveSegmenterOptions.builder()
                    .setBaseOptions(cpuBase)
                    .build()
                segmenter = InteractiveSegmenter.createFromOptions(context, cpuOpts)
                return "MediaPipe_CPU_FALLBACK"
            } else {
                throw t
            }
        }
    }

    override fun segmentIsolated(
        isolatedInputBitmap: Bitmap,
        promptXNorm: Float,
        promptYNorm: Float
    ): MagicTouchMaskData {
        val active = segmenter ?: error("MagicTouch V2 is not initialized")

        // BitmapImageBuilder wraps isolatedInputBitmap directly, and MPImage.close() recycles it!
        // Caller's original Bitmap is NEVER passed here.
        val mpImage: MPImage = BitmapImageBuilder(isolatedInputBitmap).build()
        val stroke = Stroke.builder()
            .setBrushMode(Stroke.BrushMode.POSITIVE)
            .setPoints(listOf(NormalizedKeypoint.create(promptXNorm, promptYNorm)))
            .setCompleted(true)
            .build()

        val tInfStart = SystemClock.elapsedRealtimeNanos()
        var maskImage: MPImage? = null
        try {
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
                    val channels = (available / total).coerceAtLeast(1)
                    val targetCh = if (channels >= 2) 1 else 0
                    for (i in 0 until total) {
                        probs[i] = temp[i * channels + targetCh].coerceIn(0f, 1f)
                    }
                }
            }
            val infMs = (SystemClock.elapsedRealtimeNanos() - tInfStart) / 1_000_000.0
            return MagicTouchMaskData(maskW, maskH, probs, infMs)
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

    override fun release() {
        try {
            segmenter?.close()
        } catch (_: Throwable) {
        } finally {
            segmenter = null
        }
    }
}

class MagicTouchV2Model internal constructor(
    private val context: Context,
    private val runner: MagicTouchRunner
) : FishSegmentationModel {

    constructor(context: Context) : this(context, RealMediaPipeMagicTouchRunner(context))

    override val model: CandidateModel = CandidateModel.MODEL_A_MAGICTOUCH

    private var currentBackendLabel: String = "UNLOADED"
    private var fallbackOccurred: Boolean = false
    private var fallbackReason: String? = null
    private var healthy: Boolean = true

    override val isInitialized: Boolean
        get() = runner.isReady

    override val activeBackendLabel: String
        get() = currentBackendLabel

    override suspend fun initialize(
        backend: InferenceBackend,
        cpuThreads: Int,
        nativeCounter: NativeResourceCounter?
    ): ModelInitOutcome = withContext(Dispatchers.Default) {
        val tStart = SystemClock.elapsedRealtimeNanos()
        if (runner.isReady && healthy) {
            return@withContext ModelInitOutcome(
                initDurationMs = (SystemClock.elapsedRealtimeNanos() - tStart) / 1_000_000.0,
                wasColdStart = false,
                actualBackend = currentBackendLabel,
                fallbackOccurred = fallbackOccurred,
                fallbackReason = fallbackReason
            )
        }

        if (runner.isReady && !healthy) {
            runner.release()
            nativeCounter?.onAllModelSessionsClosed(1, "Reset unhealthy MagicTouch session")
        }

        fallbackOccurred = false
        fallbackReason = null
        val fallbackMessages = mutableListOf<String>()

        currentBackendLabel = runner.initialize(backend, fallbackMessages)
        if (fallbackMessages.isNotEmpty()) {
            fallbackOccurred = true
            fallbackReason = fallbackMessages.joinToString("; ")
        }
        nativeCounter?.onSessionCreated("MagicTouch InteractiveSegmenter ($currentBackendLabel)")
        healthy = runner.isReady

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
            if (!runner.isReady) error("MagicTouch V2 is not initialized")

            val tracker = request.bitmapTracker
            val counter = request.nativeCounter
            val callerBitmap = request.imageBitmap
            check(!callerBitmap.isRecycled) { "Caller imageBitmap was already recycled prior to MagicTouch segment()" }
            tracker?.record(
                stage = "MODEL_A_PRE",
                owner = "Caller(LoadedImageInput)",
                bitmap = callerBitmap,
                recycledBefore = callerBitmap.isRecycled,
                action = "VERIFY_CALLER_BITMAP_INTACT",
                note = "Input verified non-recycled"
            )

            val tPreStart = SystemClock.elapsedRealtimeNanos()
            val px = request.detectorResult.promptPointNorm.first.coerceIn(0.01f, 0.99f)
            val py = request.detectorResult.promptPointNorm.second.coerceIn(0.01f, 0.99f)

            // CRITICAL FIX (P0-02A): Create an isolated ARGB_8888 copy whose ownership is transferred exclusively
            // to MPImage. MPImage.close() recycles its wrapped bitmap, leaving callerBitmap untouched for UI & overlay!
            val isolatedInputCopy = callerBitmap.copy(Bitmap.Config.ARGB_8888, false)
            counter?.onTempBitmapCreated(isolatedInputCopy, "MagicTouch isolated ARGB_8888 copy")
            tracker?.record(
                stage = "MODEL_A_PRE",
                owner = "MagicTouchV2Model",
                bitmap = isolatedInputCopy,
                recycledBefore = false,
                action = "CREATE_ISOLATED_ARGB8888_COPY",
                note = "Isolated copy for BitmapImageBuilder so MPImage.close() never recycles callerBitmap"
            )
            val tPreEnd = SystemClock.elapsedRealtimeNanos()

            try {
                val maskData = runner.segmentIsolated(isolatedInputCopy, px, py)

                tracker?.record(
                    stage = "MODEL_A_POST",
                    owner = "Caller(LoadedImageInput)",
                    bitmap = callerBitmap,
                    recycledBefore = callerBitmap.isRecycled,
                    action = "VERIFY_CALLER_AFTER_MPIMAGE_CLOSE",
                    note = "callerBitmap.isRecycled=${callerBitmap.isRecycled}"
                )

                check(!callerBitmap.isRecycled) {
                    "Unexpected caller bitmap recycle during MagicTouch inference!"
                }

                RawSegmentationResult(
                    probMaskWidth = maskData.width,
                    probMaskHeight = maskData.height,
                    probabilities = maskData.probabilities,
                    actualBackend = currentBackendLabel,
                    fallbackOccurred = fallbackOccurred,
                    fallbackReason = fallbackReason,
                    threadConfig = "MediaPipe_Default",
                    modelInputResolution = "${maskData.width}×${maskData.height} (MagicTouch V2 INT8)",
                    segmentPreprocessMs = (tPreEnd - tPreStart) / 1_000_000.0,
                    segmentInferenceMs = maskData.segmentInferenceMs
                )
            } catch (t: Throwable) {
                healthy = false
                throw t
            } finally {
                val alreadyRecycledByMpImage = isolatedInputCopy.isRecycled
                if (alreadyRecycledByMpImage) {
                    counter?.onTempBitmapRecycledExternally(
                        bmp = isolatedInputCopy,
                        state = "RECYCLED",
                        note = "Recycled by MPImage.close()"
                    )
                    counter?.doubleRecyclePrevented?.incrementAndGet()
                    tracker?.record(
                        stage = "MODEL_A_FINALLY",
                        owner = "MPImage",
                        bitmap = isolatedInputCopy,
                        recycledBefore = true,
                        action = "MPIMAGE_CLOSE_RECYCLED_ISOLATED_COPY",
                        note = "Double recycle avoided"
                    )
                } else {
                    counter?.safeRecycleTempBitmap(
                        bmp = isolatedInputCopy,
                        callerOwned = callerBitmap,
                        tracker = tracker,
                        stage = "MODEL_A_FINALLY",
                        owner = "MagicTouchV2Model"
                    )
                }
            }
        }

    override suspend fun release(nativeCounter: NativeResourceCounter?): Double = withContext(Dispatchers.Default) {
        val tStart = SystemClock.elapsedRealtimeNanos()
        nativeCounter?.releaseCalled?.set(true)
        val wasReady = runner.isReady
        runner.release()
        if (wasReady) {
            nativeCounter?.onAllModelSessionsClosed(1, "MagicTouchV2 released")
        }
        currentBackendLabel = "UNLOADED"
        healthy = true
        nativeCounter?.releaseSuccess?.set(!runner.isReady)
        (SystemClock.elapsedRealtimeNanos() - tStart) / 1_000_000.0
    }

    override fun verifyHealthAfterError(): Boolean = healthy && runner.isReady
}
