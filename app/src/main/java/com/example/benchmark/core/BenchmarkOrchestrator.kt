package com.example.benchmark.core

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import com.example.contour.ContourEngine
import com.example.detector.FishDetectorEngine
import com.example.evidence.EvidenceDiskStore
import com.example.mask.MaskProcessor
import com.example.models.edgesam.EdgeSamModel
import com.example.models.magictouch.MagicTouchV2Model
import com.example.models.u2netp.U2NetPModel
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withTimeout
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID

/**
 * Coordinates strictly sequential, single-model-resident benchmark runs with monotonic timing,
 * 6 memory checkpoints + 50ms sampling, 30s per-run timeout protection, clean CancellationException propagation,
 * post-error health verification, and full artifact capture.
 */
class BenchmarkOrchestrator internal constructor(
    private val telemetry: TelemetryMonitor,
    private val detectorEngine: FishDetectorEngine,
    private val maskProcessor: MaskProcessor,
    private val contourEngine: ContourEngine,
    private val diskStore: EvidenceDiskStore,
    private val engines: Map<CandidateModel, FishSegmentationModel>
) {
    constructor(
        context: Context,
        telemetry: TelemetryMonitor,
        detectorEngine: FishDetectorEngine,
        maskProcessor: MaskProcessor,
        contourEngine: ContourEngine,
        diskStore: EvidenceDiskStore
    ) : this(
        telemetry = telemetry,
        detectorEngine = detectorEngine,
        maskProcessor = maskProcessor,
        contourEngine = contourEngine,
        diskStore = diskStore,
        engines = mapOf(
            CandidateModel.MODEL_A_MAGICTOUCH to MagicTouchV2Model(context),
            CandidateModel.MODEL_B_EDGESAM to EdgeSamModel(context),
            CandidateModel.MODEL_C_U2NETP to U2NetPModel(context)
        )
    )

    private val executionMutex = Mutex()
    val resourceLedger = NativeResourceLedger()

    private var currentlyLoadedModel: CandidateModel? = null
    private var currentlyLoadedBackend: InferenceBackend? = null

    fun loadedModel(): CandidateModel? = currentlyLoadedModel

    fun getLedgerSnapshot(): List<NativeResourceLedgerEvent> = resourceLedger.snapshotEvents()

    suspend fun detectAutoShared(image: LoadedImageInput): DetectorResult =
        detectorEngine.detectAutoOnce(image.bitmap, sharedAcrossModels = true)

    fun buildFixedControlPrompt(
        pointNorm: Pair<Float, Float>?,
        roiNorm: RectF?,
        roiVerifiedByUser: Boolean = false,
        sharedAcrossModels: Boolean = true
    ): DetectorResult = detectorEngine.buildFixedControlPrompt(
        fixedManualPointNorm = pointNorm,
        fixedManualRoiNorm = roiNorm,
        roiVerifiedByUser = roiVerifiedByUser,
        sharedAcrossModels = sharedAcrossModels
    )

    suspend fun releaseActiveModel(
        releasedRunId: String = "MANUAL_RELEASE",
        stabilitySessionId: String = ""
    ): Pair<Double, MemorySample?> = executionMutex.withLock {
        val active = currentlyLoadedModel ?: return@withLock 0.0 to null
        val counter = NativeResourceCounter(
            ledger = resourceLedger,
            model = active,
            runId = releasedRunId,
            stabilitySessionId = stabilitySessionId
        )
        val releaseMs = engines.getValue(active).release(counter)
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
        comparisonMode: String,
        comparisonGroupId: String = "",
        fixedManualPointNorm: Pair<Float, Float>? = null,
        fixedManualRoiNorm: RectF? = null,
        roiVerifiedByUser: Boolean = false,
        precomputedDetectorResult: DetectorResult? = null,
        roiGeometryMode: RoiGeometryMode = if (targetModel == CandidateModel.MODEL_C_U2NETP) RoiGeometryMode.C1_STRETCH else RoiGeometryMode.NA,
        matrixCategory: String = "",
        matrixAdmissionStatus: String = "SINGLE_RUN",
        stabilitySessionId: String = "",
        referenceMask: ReferenceMaskInput? = null,
        cpuThreads: Int = 4,
        timeoutMs: Long = 30_000L,
        forceReleaseAfterRun: Boolean = (testMode == TestMode.COLD)
    ): BenchmarkRunArtifacts = executionMutex.withLock {
        val t00Ns = telemetry.nowNs()
        val runId = buildRunId(targetModel)
        val bitmapTracker = BitmapLifecycleTracker(runId, targetModel.id, t00Ns)
        val nativeCounter = NativeResourceCounter(
            ledger = resourceLedger,
            model = targetModel,
            runId = runId,
            stabilitySessionId = stabilitySessionId
        )
        val (batteryPct, batteryTemp, thermalStatus) = telemetry.readBatteryAndThermal()
        val allSamples = mutableListOf<MemorySample>()

        check(!image.bitmap.isRecycled) { "Loaded image bitmap is already recycled before run $runId" }
        diskStore.persistSourceImageIfAbsent(image.sha256, image.bitmap)

        // Release any other model (strictly single model in memory), or release self in COLD mode
        val loaded = currentlyLoadedModel
        if (loaded != null && (loaded != targetModel || testMode == TestMode.COLD || currentlyLoadedBackend != requestedBackend)) {
            val prevCounter = if (loaded == targetModel) {
                nativeCounter
            } else {
                NativeResourceCounter(
                    ledger = resourceLedger,
                    model = loaded,
                    runId = runId,
                    stabilitySessionId = stabilitySessionId
                )
            }
            engines.getValue(loaded).release(prevCounter)
            currentlyLoadedModel = null
            currentlyLoadedBackend = null
        }

        val engine = engines.getValue(targetModel)
        val isColdRun = !engine.isInitialized

        // Checkpoint 1: BEFORE_LOAD
        val beforeLoadSample = telemetry.captureSample("BEFORE_LOAD", t00Ns)
        allSamples.add(beforeLoadSample)

        var afterLoadSample: MemorySample? = null
        var beforeInferenceSample: MemorySample? = null
        var afterInferenceSample: MemorySample? = null
        var afterReleaseSample: MemorySample? = null

        var modelInitMs = 0.0
        var actualBackend = engine.activeBackendLabel
        var fallbackOccurred = false
        var initError: String? = null
        var initStacktrace: String? = null
        var postErrorState = "HEALTHY"

        // T01: Model initialization
        try {
            val initOutcome = withTimeout(timeoutMs) {
                engine.initialize(requestedBackend, cpuThreads, nativeCounter)
            }
            modelInitMs = initOutcome.initDurationMs
            actualBackend = initOutcome.actualBackend
            fallbackOccurred = initOutcome.fallbackOccurred
            currentlyLoadedModel = targetModel
            currentlyLoadedBackend = requestedBackend
        } catch (t: Throwable) {
            if (t is CancellationException && t !is TimeoutCancellationException) {
                throw t
            }
            initStacktrace = t.stackTraceToString()
            initError = if (t is TimeoutCancellationException) {
                "MODEL_INIT_TIMEOUT (${timeoutMs}ms)"
            } else {
                "MODEL_INIT_ERROR: ${t.message ?: t.javaClass.simpleName}"
            }
            if (!engine.verifyHealthAfterError()) {
                engine.release(nativeCounter)
                currentlyLoadedModel = null
                currentlyLoadedBackend = null
                postErrorState = "RELEASED_AFTER_INIT_ERROR"
            } else {
                postErrorState = "INTACT_AFTER_INIT_ERROR"
            }
        }

        // Checkpoint 2: AFTER_LOAD
        afterLoadSample = telemetry.captureSample("AFTER_LOAD", t00Ns)
        allSamples.add(afterLoadSample)

        // T03 & T04: Detector + Prompt Generation
        val isFixedManual = comparisonMode == ComparisonProtocol.FIXED_PROMPT_CONTROL.id ||
            fixedManualPointNorm != null || fixedManualRoiNorm != null
        val detectorResult = precomputedDetectorResult ?: if (isFixedManual) {
            detectorEngine.buildFixedControlPrompt(
                fixedManualPointNorm = fixedManualPointNorm,
                fixedManualRoiNorm = fixedManualRoiNorm,
                roiVerifiedByUser = roiVerifiedByUser,
                sharedAcrossModels = false
            )
        } else {
            detectorEngine.detectAutoOnce(image.bitmap, sharedAcrossModels = false)
        }

        if (initError != null) {
            val totalMs = telemetry.elapsedMs(t00Ns)
            val spec = ModelRegistry.specs.getValue(targetModel)
            val audit = nativeCounter.buildAudit(
                runId = runId,
                modelId = targetModel.id,
                backend = actualBackend,
                callerBitmapIntact = !image.bitmap.isRecycled,
                sessionNullAfterRelease = engine.isNativeResourceNull(),
                postErrorHealth = postErrorState,
                notes = initError
            )
            return@withLock BenchmarkRunArtifacts(
                runId = runId,
                model = targetModel,
                testMode = testMode,
                comparisonMode = comparisonMode,
                comparisonGroupId = comparisonGroupId,
                matrixAdmissionStatus = matrixAdmissionStatus,
                roiGeometryMode = roiGeometryMode,
                matrixCategory = matrixCategory,
                requestedBackend = requestedBackend,
                actualBackend = actualBackend,
                fallbackOccurred = fallbackOccurred,
                isColdModelRun = isColdRun,
                isFixedManualPrompt = isFixedManual,
                status = if (initError.contains("TIMEOUT")) RunStatus.TIMEOUT else RunStatus.ERROR,
                errorMessage = initError,
                fullStacktrace = initStacktrace,
                postErrorModelState = postErrorState,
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
                    beforeInference = null,
                    duringInferencePeak = afterLoadSample,
                    afterInference = afterLoadSample,
                    afterRelease = afterReleaseSample,
                    samples = allSamples,
                    batteryLevelPct = batteryPct,
                    batteryTempCelsius = batteryTemp,
                    thermalStatus = thermalStatus
                ),
                contour = null,
                qualityMetrics = null,
                bitmapEvents = bitmapTracker.snapshot(),
                nativeAudit = audit,
                ledgerEventsSnapshot = resourceLedger.snapshotEvents(),
                originalMaskBitmap = null,
                processedMaskBitmap = null,
                overlayBitmap = null,
                createdAtEpochMs = System.currentTimeMillis()
            )
        }

        // Checkpoint 3: BEFORE_INFERENCE
        beforeInferenceSample = telemetry.captureSample("BEFORE_INFERENCE", t00Ns)
        allSamples.add(beforeInferenceSample)

        // T05..T07: Segmentation + Mask Postprocess + Closed Contour Generation
        var segResult: RawSegmentationResult? = null
        var maskPostMs = 0.0
        var contourGenMs = 0.0
        var runStatus = RunStatus.SUCCESS
        var errorMsg: String? = null
        var fullStacktrace: String? = null
        var maskSha256 = ""
        var contourResult: ContourResult? = null
        var qualityMetrics: SegmentationQualityMetrics? = null
        var origMaskBmp: Bitmap? = null
        var procMaskBmp: Bitmap? = null
        var overlayBmp: Bitmap? = null

        val segStageStartNs = telemetry.nowNs()
        coroutineScope {
            val (infSamples, samplerJob) = telemetry.startInferenceSampling(this, t00Ns, intervalMs = 50L)
            try {
                withTimeout(timeoutMs) {
                    val raw = engine.segment(
                        SegmentationRequest(
                            runId = runId,
                            imageBitmap = image.bitmap,
                            detectorResult = detectorResult,
                            backend = requestedBackend,
                            cpuThreads = cpuThreads,
                            roiGeometryMode = roiGeometryMode,
                            bitmapTracker = bitmapTracker,
                            nativeCounter = nativeCounter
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
                        promptYNorm = detectorResult.promptPointNorm.second,
                        tracker = bitmapTracker,
                        nativeCounter = nativeCounter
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
                        postErrorState = if (engine.verifyHealthAfterError()) "HEALTHY_EMPTY_MASK" else "UNHEALTHY"
                    } else {
                        contourResult = contour
                        overlayBmp = contourEngine.renderOverlayBitmap(
                            original = image.bitmap,
                            maskOutcome = processed,
                            contour = contour,
                            detector = detectorResult,
                            tracker = bitmapTracker,
                            nativeCounter = nativeCounter
                        )
                    }
                    qualityMetrics = QualityMetricsCalculator.compute(
                        maskOutcome = processed,
                        contour = contour,
                        promptXNorm = detectorResult.promptPointNorm.first,
                        promptYNorm = detectorResult.promptPointNorm.second,
                        referenceMask = referenceMask
                    )
                    contourGenMs = telemetry.elapsedMs(tContourStart)
                }
            } catch (t: Throwable) {
                if (t is CancellationException && t !is TimeoutCancellationException) {
                    throw t
                }
                fullStacktrace = t.stackTraceToString()
                runStatus = if (t is TimeoutCancellationException) RunStatus.TIMEOUT else RunStatus.ERROR
                errorMsg = if (t is TimeoutCancellationException) {
                    "RUN_TIMEOUT (>${timeoutMs}ms)"
                } else {
                    "${t.javaClass.simpleName}: ${t.message ?: "Unknown failure"}"
                }
                if (!engine.verifyHealthAfterError()) {
                    engine.release(nativeCounter)
                    currentlyLoadedModel = null
                    currentlyLoadedBackend = null
                    postErrorState = "RELEASED_AFTER_ERROR"
                } else {
                    postErrorState = "INTACT_AFTER_ERROR"
                }
            } finally {
                samplerJob.cancel()
                synchronized(infSamples) {
                    allSamples.addAll(infSamples)
                }
            }
        }

        // Checkpoint 5: AFTER_INFERENCE
        afterInferenceSample = telemetry.captureSample("AFTER_INFERENCE", t00Ns)
        allSamples.add(afterInferenceSample)

        // Checkpoint 6: AFTER_RELEASE (if COLD or forced release)
        var releaseMs = 0.0
        if (forceReleaseAfterRun && engine.isInitialized) {
            releaseMs = engine.release(nativeCounter)
            currentlyLoadedModel = null
            currentlyLoadedBackend = null
            afterReleaseSample = telemetry.captureSample("AFTER_RELEASE", t00Ns)
            allSamples.add(afterReleaseSample)
            if (runStatus == RunStatus.SUCCESS) {
                postErrorState = "RELEASED"
            }
        }

        // Checkpoint 4: DURING_INFERENCE_PEAK (max across inference window, tagged cleanly)
        val peakRaw = allSamples.maxByOrNull { it.appPssMb } ?: afterInferenceSample
        val duringInfPeakSample = peakRaw.copy(phase = "DURING_INFERENCE_PEAK")

        val segToDoneMs = telemetry.elapsedMs(segStageStartNs)
        val e2eToDoneMs = telemetry.elapsedMs(t00Ns)
        val spec = ModelRegistry.specs.getValue(targetModel)
        val callerIntact = !image.bitmap.isRecycled

        val audit = nativeCounter.buildAudit(
            runId = runId,
            modelId = targetModel.id,
            backend = actualBackend,
            callerBitmapIntact = callerIntact,
            sessionNullAfterRelease = engine.isNativeResourceNull(),
            postErrorHealth = postErrorState,
            notes = errorMsg ?: "OK"
        )

        BenchmarkRunArtifacts(
            runId = runId,
            model = targetModel,
            testMode = testMode,
            comparisonMode = comparisonMode,
            comparisonGroupId = comparisonGroupId,
            matrixAdmissionStatus = matrixAdmissionStatus,
            roiGeometryMode = segResult?.roiGeometryMode ?: roiGeometryMode,
            matrixCategory = matrixCategory,
            requestedBackend = requestedBackend,
            actualBackend = actualBackend,
            fallbackOccurred = fallbackOccurred,
            isColdModelRun = isColdRun,
            isFixedManualPrompt = isFixedManual,
            status = runStatus,
            errorMessage = errorMsg,
            fullStacktrace = fullStacktrace,
            postErrorModelState = postErrorState,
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
                uiFirstFrameDrawMs = 0.0,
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
                beforeInference = beforeInferenceSample,
                duringInferencePeak = duringInfPeakSample,
                afterInference = afterInferenceSample,
                afterRelease = afterReleaseSample,
                samples = allSamples,
                batteryLevelPct = batteryPct,
                batteryTempCelsius = batteryTemp,
                thermalStatus = thermalStatus
            ),
            contour = contourResult,
            qualityMetrics = qualityMetrics,
            bitmapEvents = bitmapTracker.snapshot(),
            nativeAudit = audit,
            ledgerEventsSnapshot = resourceLedger.snapshotEvents(),
            originalMaskBitmap = origMaskBmp,
            processedMaskBitmap = procMaskBmp,
            overlayBitmap = overlayBmp,
            createdAtEpochMs = System.currentTimeMillis()
        )
    }

    /**
     * P0-02B 3-round memory stability test:
     * Each round: Release -> 1x COLD -> 10x WARM -> RELEASE -> wait 450ms (natural runtime settle, NO System.gc) -> 1x COLD -> RELEASE.
     */
    suspend fun runMemoryStabilityRound(
        stabilitySessionId: String,
        roundIndex: Int,
        image: LoadedImageInput,
        targetModel: CandidateModel,
        requestedBackend: InferenceBackend,
        fixedPointNorm: Pair<Float, Float>?,
        fixedRoiNorm: RectF?,
        roiVerifiedByUser: Boolean = false,
        cpuThreads: Int,
        onStepArtifact: suspend (BenchmarkRunArtifacts, MemoryStabilityRoundRecord) -> Unit
    ) {
        val controlPrompt = buildFixedControlPrompt(
            pointNorm = fixedPointNorm,
            roiNorm = fixedRoiNorm,
            roiVerifiedByUser = roiVerifiedByUser,
            sharedAcrossModels = true
        )
        val groupId = "${stabilitySessionId}_r${roundIndex}"
        var stepCounter = 0

        suspend fun runAndRecord(stepType: String, mode: TestMode, releaseAfter: Boolean) {
            stepCounter++
            val art = executeSingleRun(
                image = image,
                targetModel = targetModel,
                testMode = mode,
                requestedBackend = requestedBackend,
                comparisonMode = TestMode.MEMORY_STABILITY.id,
                comparisonGroupId = groupId,
                roiVerifiedByUser = roiVerifiedByUser,
                precomputedDetectorResult = controlPrompt,
                matrixAdmissionStatus = "MEMORY_STABILITY",
                stabilitySessionId = stabilitySessionId,
                cpuThreads = cpuThreads,
                forceReleaseAfterRun = releaseAfter
            )
            val bLoad = art.memory.beforeLoad
            val aLoad = art.memory.afterLoad
            val bInf = art.memory.beforeInference
            val pInf = art.memory.duringInferencePeak
            val aInf = art.memory.afterInference
            val aRel = art.memory.afterRelease
            val rec = MemoryStabilityRoundRecord(
                stabilitySessionId = stabilitySessionId,
                modelId = targetModel.id,
                roundIndex = roundIndex,
                stepIndex = stepCounter,
                stepType = stepType,
                runId = art.runId,
                beforeLoadPssMb = bLoad?.appPssMb ?: 0.0,
                afterLoadPssMb = aLoad?.appPssMb ?: 0.0,
                beforeInfPssMb = bInf?.appPssMb ?: 0.0,
                peakInfPssMb = pInf?.appPssMb ?: 0.0,
                afterInfPssMb = aInf?.appPssMb ?: 0.0,
                afterReleasePssMb = aRel?.appPssMb ?: 0.0,
                beforeLoadNativeMb = bLoad?.nativeHeapAllocatedMb ?: 0.0,
                afterLoadNativeMb = aLoad?.nativeHeapAllocatedMb ?: 0.0,
                beforeInfNativeMb = bInf?.nativeHeapAllocatedMb ?: 0.0,
                peakInfNativeMb = pInf?.nativeHeapAllocatedMb ?: 0.0,
                afterInfNativeMb = aInf?.nativeHeapAllocatedMb ?: 0.0,
                afterReleaseNativeMb = aRel?.nativeHeapAllocatedMb ?: 0.0,
                privateDirtyPeakMb = art.memory.samples.maxOfOrNull { it.appPrivateDirtyMb } ?: 0.0,
                netRetentionPssMb = if (aRel != null && bLoad != null) aRel.appPssMb - bLoad.appPssMb else 0.0,
                netRetentionNativeMb = if (aRel != null && bLoad != null) aRel.nativeHeapAllocatedMb - bLoad.nativeHeapAllocatedMb else 0.0
            )
            onStepArtifact(art, rec)
        }

        // Step 1: Cold start (keeps loaded for warm sequence)
        runAndRecord("COLD_INIT", TestMode.COLD, releaseAfter = false)
        // Steps 2..11: 10x Warm inferences
        for (w in 1..10) {
            runAndRecord("WARM_$w", TestMode.WARM, releaseAfter = (w == 10))
        }
        // Natural runtime settle window (NO System.gc)
        delay(450L)
        // Step 12: Re-init Cold + immediate Release to verify clean re-loadability & release
        runAndRecord("POST_RELEASE_RELOAD_COLD", TestMode.COLD, releaseAfter = true)
    }

    private fun buildRunId(model: CandidateModel): String {
        val ts = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val shortUuid = UUID.randomUUID().toString().take(6)
        return "${model.folderName}_${ts}_$shortUuid"
    }
}
