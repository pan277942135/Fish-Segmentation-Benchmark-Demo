package com.example.benchmark.core

import android.content.Context
import android.graphics.RectF
import android.os.SystemClock
import com.example.contour.ContourEngine
import com.example.detector.FishDetectorEngine
import com.example.evidence.EvidenceDiskStore
import com.example.mask.MaskProcessor
import com.example.models.edgesam.EdgeSamModel
import com.example.models.magictouch.MagicTouchV2Model
import com.example.models.u2netp.U2NetPModel
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withTimeout
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID

/**
 * Coordinates strictly sequential, single-model-resident benchmark runs with monotonic timing,
 * 50ms memory sampling, 30s per-run timeout protection, and full artifact capture.
 */
class BenchmarkOrchestrator(
    context: Context,
    private val telemetry: TelemetryMonitor,
    private val detectorEngine: FishDetectorEngine,
    private val maskProcessor: MaskProcessor,
    private val contourEngine: ContourEngine,
    private val diskStore: EvidenceDiskStore
) {
    private val executionMutex = Mutex()

    private val engines: Map<CandidateModel, FishSegmentationModel> = mapOf(
        CandidateModel.MODEL_A_MAGICTOUCH to MagicTouchV2Model(context),
        CandidateModel.MODEL_B_EDGESAM to EdgeSamModel(context),
        CandidateModel.MODEL_C_U2NETP to U2NetPModel(context)
    )

    private var currentlyLoadedModel: CandidateModel? = null
    private var currentlyLoadedBackend: InferenceBackend? = null
    private var lastCompletedRunId: String? = null
    private var lastCompletedRunRelDir: String? = null

    fun loadedModel(): CandidateModel? = currentlyLoadedModel

    suspend fun releaseActiveModel(): Pair<Double, MemorySample?> = executionMutex.withLock {
        val active = currentlyLoadedModel ?: return@withLock 0.0 to null
        val releaseMs = engines.getValue(active).release()
        currentlyLoadedModel = null
        currentlyLoadedBackend = null
        val sample = telemetry.captureSample("AFTER_RELEASE", telemetry.nowNs())
        releaseMs to sample
    }

    suspend fun executeSingleRun(
        image: LoadedImageInput,
        targetModel: CandidateModel,
        testMode: TestMode,
        requestedBackend: InferenceBackend,
        fixedManualPointNorm: Pair<Float, Float>?,
        fixedManualRoiNorm: RectF?,
        cpuThreads: Int = 4,
        timeoutMs: Long = 30_000L
    ): BenchmarkRunArtifacts = executionMutex.withLock {
        val t00Ns = telemetry.nowNs()
        val runId = buildRunId(targetModel)
        val (batteryPct, batteryTemp, thermalStatus) = telemetry.readBatteryAndThermal()
        val allSamples = mutableListOf<MemorySample>()

        // Persist deduplicated source image first
        diskStore.persistSourceImageIfAbsent(image.sha256, image.bitmap)

        // Release any other model (strictly single model in memory), or release self in COLD mode
        val loaded = currentlyLoadedModel
        if (loaded != null && (loaded != targetModel || testMode == TestMode.COLD || currentlyLoadedBackend != requestedBackend)) {
            engines.getValue(loaded).release()
            currentlyLoadedModel = null
            currentlyLoadedBackend = null
        }

        val engine = engines.getValue(targetModel)
        val isColdRun = !engine.isInitialized

        val beforeLoadSample = telemetry.captureSample("BEFORE_LOAD", t00Ns)
        allSamples.add(beforeLoadSample)

        var afterLoadSample: MemorySample? = null
        var afterInferenceSample: MemorySample? = null
        var afterReleaseSample: MemorySample? = null

        var modelInitMs = 0.0
        var actualBackend = engine.activeBackendLabel
        var fallbackOccurred = false
        var initError: String? = null

        // T01: Model initialization
        try {
            val initOutcome = withTimeout(timeoutMs) {
                engine.initialize(requestedBackend, cpuThreads)
            }
            modelInitMs = initOutcome.initDurationMs
            actualBackend = initOutcome.actualBackend
            fallbackOccurred = initOutcome.fallbackOccurred
            currentlyLoadedModel = targetModel
            currentlyLoadedBackend = requestedBackend
        } catch (t: Throwable) {
            initError = if (t is TimeoutCancellationException) {
                "MODEL_INIT_TIMEOUT (${timeoutMs}ms)"
            } else {
                "MODEL_INIT_ERROR: ${t.message ?: t.javaClass.simpleName}"
            }
        }

        afterLoadSample = telemetry.captureSample("AFTER_LOAD", t00Ns)
        allSamples.add(afterLoadSample)

        // T03 & T04: Detector + Prompt Generation
        val isFixedManual = fixedManualPointNorm != null || fixedManualRoiNorm != null
        val detectorResult = detectorEngine.detectOrUseFixedPrompt(
            bitmap = image.bitmap,
            fixedManualPointNorm = fixedManualPointNorm,
            fixedManualRoiNorm = fixedManualRoiNorm
        )

        if (initError != null) {
            val totalMs = telemetry.elapsedMs(t00Ns)
            val spec = ModelRegistry.specs.getValue(targetModel)
            return@withLock BenchmarkRunArtifacts(
                runId = runId,
                model = targetModel,
                testMode = testMode,
                requestedBackend = requestedBackend,
                actualBackend = actualBackend,
                fallbackOccurred = fallbackOccurred,
                isColdModelRun = isColdRun,
                isFixedManualPrompt = isFixedManual,
                status = if (initError.contains("TIMEOUT")) RunStatus.TIMEOUT else RunStatus.ERROR,
                errorMessage = initError,
                imageSha256 = image.sha256,
                imageWidth = image.width,
                imageHeight = image.height,
                maskSha256 = "",
                modelVersion = spec.version,
                modelInputResolution = spec.inputResolution,
                threadConfig = "threads=$cpuThreads",
                detectorResult = detectorResult,
                timings = StageTimings(
                    t00StartRealtimeNs = t00Ns,
                    modelInitMs = modelInitMs,
                    preprocessDecodeMs = image.decodeDurationMs,
                    detectorMs = detectorResult.detectorDurationMs,
                    promptGenerationMs = detectorResult.promptGenDurationMs,
                    segmentPreprocessMs = 0.0,
                    segmentInferenceMs = 0.0,
                    maskPostprocessMs = 0.0,
                    contourGenerationMs = 0.0,
                    uiFirstFrameDrawMs = 0.0,
                    segmentToContourVisibleMs = 0.0,
                    fullTestE2eMs = totalMs
                ),
                memory = MemoryTelemetry(
                    beforeLoad = beforeLoadSample,
                    afterLoad = afterLoadSample,
                    duringInferencePeak = afterLoadSample,
                    afterInference = afterLoadSample,
                    afterRelease = afterReleaseSample,
                    samples = allSamples,
                    batteryLevelPct = batteryPct,
                    batteryTempCelsius = batteryTemp,
                    thermalStatus = thermalStatus
                ),
                contour = null,
                originalMaskBitmap = null,
                processedMaskBitmap = null,
                overlayBitmap = null,
                createdAtEpochMs = System.currentTimeMillis()
            )
        }

        // T05..T07: Segmentation + Mask Postprocess + Closed Contour Generation with 30s timeout & 50ms memory sampling
        var segResult: RawSegmentationResult? = null
        var maskPostMs = 0.0
        var contourGenMs = 0.0
        var runStatus = RunStatus.SUCCESS
        var errorMsg: String? = null
        var maskSha256 = ""
        var contourResult: ContourResult? = null
        var origMaskBmp: android.graphics.Bitmap? = null
        var procMaskBmp: android.graphics.Bitmap? = null
        var overlayBmp: android.graphics.Bitmap? = null

        val segStageStartNs = telemetry.nowNs()
        coroutineScope {
            val (infSamples, samplerJob) = telemetry.startInferenceSampling(this, t00Ns, intervalMs = 50L)
            try {
                withTimeout(timeoutMs) {
                    val raw = engine.segment(
                        SegmentationRequest(
                            imageBitmap = image.bitmap,
                            detectorResult = detectorResult,
                            backend = requestedBackend,
                            cpuThreads = cpuThreads
                        )
                    )
                    segResult = raw
                    actualBackend = raw.actualBackend
                    fallbackOccurred = raw.fallbackOccurred

                    // T06: Mask recovery & postprocess
                    val tMaskStart = telemetry.nowNs()
                    val processed = maskProcessor.process(
                        raw = raw,
                        targetWidth = image.width,
                        targetHeight = image.height,
                        promptXNorm = detectorResult.promptPointNorm.first,
                        promptYNorm = detectorResult.promptPointNorm.second
                    )
                    maskPostMs = telemetry.elapsedMs(tMaskStart)
                    maskSha256 = processed.maskSha256
                    origMaskBmp = processed.originalMaskBitmap
                    procMaskBmp = processed.processedMaskBitmap

                    // T07: Real closed contour extraction & overlay
                    val tContourStart = telemetry.nowNs()
                    val contour = contourEngine.extractContour(processed)
                    if (contour == null) {
                        runStatus = RunStatus.ERROR
                        errorMsg = "分割 Mask 为空，未生成有效闭合鱼体轮廓"
                    } else {
                        contourResult = contour
                        overlayBmp = contourEngine.renderOverlayBitmap(
                            original = image.bitmap,
                            maskOutcome = processed,
                            contour = contour,
                            detector = detectorResult
                        )
                    }
                    contourGenMs = telemetry.elapsedMs(tContourStart)
                }
            } catch (t: Throwable) {
                runStatus = if (t is TimeoutCancellationException) RunStatus.TIMEOUT else RunStatus.ERROR
                errorMsg = if (t is TimeoutCancellationException) {
                    "RUN_TIMEOUT (>${timeoutMs}ms)"
                } else {
                    t.message ?: t.javaClass.simpleName
                }
            } finally {
                samplerJob.cancel()
                synchronized(infSamples) {
                    allSamples.addAll(infSamples)
                }
            }
        }

        afterInferenceSample = telemetry.captureSample("AFTER_INFERENCE", t00Ns)
        allSamples.add(afterInferenceSample)

        var releaseMs = 0.0
        if (testMode == TestMode.COLD) {
            releaseMs = engine.release()
            currentlyLoadedModel = null
            currentlyLoadedBackend = null
            afterReleaseSample = telemetry.captureSample("AFTER_RELEASE", t00Ns)
            allSamples.add(afterReleaseSample)
        }

        val peakSample = allSamples.maxByOrNull { it.appPssMb } ?: afterInferenceSample
        val segToDoneMs = telemetry.elapsedMs(segStageStartNs)
        val e2eToDoneMs = telemetry.elapsedMs(t00Ns)
        val spec = ModelRegistry.specs.getValue(targetModel)

        BenchmarkRunArtifacts(
            runId = runId,
            model = targetModel,
            testMode = testMode,
            requestedBackend = requestedBackend,
            actualBackend = actualBackend,
            fallbackOccurred = fallbackOccurred,
            isColdModelRun = isColdRun,
            isFixedManualPrompt = isFixedManual,
            status = runStatus,
            errorMessage = errorMsg,
            imageSha256 = image.sha256,
            imageWidth = image.width,
            imageHeight = image.height,
            maskSha256 = maskSha256,
            modelVersion = spec.version,
            modelInputResolution = segResult?.modelInputResolution ?: spec.inputResolution,
            threadConfig = segResult?.threadConfig ?: "threads=$cpuThreads",
            detectorResult = detectorResult,
            timings = StageTimings(
                t00StartRealtimeNs = t00Ns,
                modelInitMs = modelInitMs,
                preprocessDecodeMs = image.decodeDurationMs,
                detectorMs = detectorResult.detectorDurationMs,
                promptGenerationMs = detectorResult.promptGenDurationMs,
                segmentPreprocessMs = segResult?.segmentPreprocessMs ?: 0.0,
                segmentInferenceMs = segResult?.segmentInferenceMs ?: 0.0,
                maskPostprocessMs = maskPostMs,
                contourGenerationMs = contourGenMs,
                uiFirstFrameDrawMs = 0.0, // Updated upon real Compose VSYNC frame callback
                segmentToContourVisibleMs = segToDoneMs,
                fullTestE2eMs = e2eToDoneMs,
                modelReleaseMs = releaseMs,
                encoderExecMs = segResult?.encoderExecMs,
                encoderOutputReadMs = segResult?.encoderOutputReadMs,
                decoderExecMs = segResult?.decoderExecMs,
                decoderOutputReadMs = segResult?.decoderOutputReadMs
            ),
            memory = MemoryTelemetry(
                beforeLoad = beforeLoadSample,
                afterLoad = afterLoadSample,
                duringInferencePeak = peakSample,
                afterInference = afterInferenceSample,
                afterRelease = afterReleaseSample,
                samples = allSamples,
                batteryLevelPct = batteryPct,
                batteryTempCelsius = batteryTemp,
                thermalStatus = thermalStatus
            ),
            contour = contourResult,
            originalMaskBitmap = origMaskBmp,
            processedMaskBitmap = procMaskBmp,
            overlayBitmap = overlayBmp,
            createdAtEpochMs = System.currentTimeMillis()
        )
    }

    private fun buildRunId(model: CandidateModel): String {
        val ts = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val shortUuid = UUID.randomUUID().toString().take(6)
        return "${model.folderName}_${ts}_$shortUuid"
    }
}
