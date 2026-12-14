package com.example.benchmark.core

import android.graphics.Bitmap
import android.graphics.RectF

enum class CandidateModel(
    val id: String,
    val shortCode: String,
    val displayName: String,
    val runtimeLabel: String,
    val folderName: String
) {
    MODEL_A_MAGICTOUCH(
        id = "model_a_magictouch_v2",
        shortCode = "Model A",
        displayName = "MediaPipe MagicTouch V2",
        runtimeLabel = "MediaPipe Tasks Vision (INT8)",
        folderName = "Model_A"
    ),
    MODEL_B_EDGESAM(
        id = "model_b_edgesam_3x",
        shortCode = "Model B",
        displayName = "EdgeSAM 3x",
        runtimeLabel = "ONNX Runtime ARM64 (Encoder+Decoder)",
        folderName = "Model_B"
    ),
    MODEL_C_U2NETP(
        id = "model_c_u2netp",
        shortCode = "Model C",
        displayName = "U²-NetP (ROI Salient Foreground)",
        runtimeLabel = "ONNX Runtime ARM64 (320×320)",
        folderName = "Model_C"
    )
}

enum class TestMode(val id: String, val label: String, val description: String) {
    SINGLE("single", "单次测试", "按当前模型加载状态执行一次完整分割"),
    COLD("cold", "冷模型", "强制先释放当前模型，再重新初始化并推理"),
    WARM("warm", "热模型", "保持模型已初始化状态，执行完整前向推理（不复用旧结果）"),
    CONTINUOUS("continuous", "连续测试 (20次)", "同一照片连续执行 N 次完整推理验证稳定性"),
    BATCH("batch", "批量多图", "依次对多张选定鱼获照片执行独立推理"),
    FAIR_ABC_SUITE("fair_abc", "三模型公平连测", "同一照片按当前对照协议依次运行 A → B → C"),
    MEMORY_STABILITY("memory_stability", "3轮内存稳定", "1x冷启动→10x热推理→释放→回落→冷启动×3轮审计"),
    ROI_GEOMETRY_AB("roi_geometry_ab", "Model C 几何对照", "同一图/ROI 对比 C1 Stretch 与 C2 Letterbox"),
    TEST_MATRIX("test_matrix", "5类测试矩阵", "按 5 类场景槽位依次运行固定提示与自动检测对照")
}

enum class ComparisonProtocol(val id: String, val label: String) {
    FIXED_PROMPT_CONTROL("FIXED_PROMPT_CONTROL", "固定提示对照"),
    AUTO_DETECT_END_TO_END("AUTO_DETECT_END_TO_END", "端到端自动检测")
}

enum class RoiGeometryMode(val id: String, val label: String) {
    NA("NA", "N/A"),
    C1_STRETCH("C1_STRETCH", "C1 Stretch (直接拉伸)"),
    C2_LETTERBOX("C2_LETTERBOX", "C2 Letterbox (等比填充)")
}

enum class InferenceBackend(val id: String, val label: String) {
    CPU("cpu", "CPU 基线"),
    GPU("gpu", "GPU / Delegate"),
    NNAPI("nnapi", "NNAPI 加速")
}

enum class RunStatus {
    SUCCESS,
    TIMEOUT,
    CANCELLED,
    ERROR,
    MODEL_BLOCKED
}

enum class PromptSource {
    MLKIT_OBJECT_DETECTOR,
    DETECTOR_FALLBACK,
    FIXED_MANUAL_PROMPT
}

enum class MatrixAdmissionStatus(val label: String) {
    EMPTY_FORBIDDEN("BLOCKED_EMPTY"),
    DUPLICATE_SHA_FORBIDDEN("BLOCKED_DUPLICATE_SHA"),
    PARTIAL_MATRIX("PARTIAL_MATRIX"),
    FULL_MATRIX("FULL_MATRIX")
}

enum class TestImageCategory(val id: String, val label: String) {
    HIGH_CONTRAST_CLEAN("high_contrast_clean", "1. 纯色高对比"),
    COMPLEX_DECK_CLUTTER("complex_deck_clutter", "2. 船板/水桶杂物背景"),
    HANDHELD_OCCLUSION("handheld_occlusion", "3. 手握鱼身部分遮挡"),
    LOW_LIGHT_WET_REFLECTION("low_light_wet_reflection", "4. 弱光反光湿滑鱼体"),
    MULTI_FISH_OR_SLENDER_TAIL("multi_fish_or_slender_tail", "5. 多鱼干扰/细长长尾")
}

data class ConfirmedRoiPrompt(
    val imageSha256: String,
    val roiNorm: RectF,
    val promptPointNorm: Pair<Float, Float>,
    val roiVerifiedByUser: Boolean,
    val roiSource: String,
    val roiConfirmationStatus: String
)

data class MatrixSlotItem(
    val slotId: String,
    val category: TestImageCategory,
    val image: LoadedImageInput? = null,
    val imageSourceType: String = "UNASSIGNED", // CUSTOM_GALLERY / BUNDLED_SAMPLE / UNASSIGNED
    val controlRoiNorm: RectF = RectF(0.14f, 0.22f, 0.86f, 0.78f),
    val controlPointNorm: Pair<Float, Float> = Pair(0.50f, 0.50f),
    val roiVerifiedByUser: Boolean = false,
    val roiConfirmationStatus: String = "ROI_UNVERIFIED",
    val roiSource: String = "DEFAULT_UNVERIFIED_ROI",
    val referenceMaskBinary: BooleanArray? = null,
    val referenceMaskWidth: Int = 0,
    val referenceMaskHeight: Int = 0
)

data class MatrixReadinessReport(
    val admissionStatus: MatrixAdmissionStatus,
    val assignedSlots: Int,
    val totalSlots: Int,
    val uniqueShaCount: Int,
    val duplicateShas: List<String>,
    val customGalleryCount: Int,
    val bundledSampleCount: Int,
    val allCategoriesCovered: Boolean,
    val verifiedRoiCount: Int,
    val unverifiedRoiCount: Int,
    val fullMatrixPassEligible: Boolean,
    val verdictTag: String, // BLOCKED / PARTIAL_MATRIX / FULL_MATRIX_PASS_ELIGIBLE
    val blockingReason: String?
)

data class ModelResourceSpec(
    val model: CandidateModel,
    val version: String,
    val commitOrRelease: String,
    val sourceOrigin: String,
    val downloadUrl: String,
    val assetPaths: List<String>,
    val sha256ByAsset: Map<String, String>,
    val totalSizeBytes: Long,
    val quantization: String,
    val inputResolution: String,
    val inputTensors: String,
    val outputTensors: String,
    val preprocessingSpec: String,
    val runtimeEngine: String,
    val supportedBackends: List<InferenceBackend>,
    val licenseName: String,
    val licenseScope: String,
    val isSaliencyModel: Boolean = false
)

data class DetectorResult(
    val detectorRunId: String,
    val detectorStatus: String, // MLKIT_SUCCESS / DETECTOR_FALLBACK / FIXED_CONTROL_ROI
    val fallbackReason: String?,
    val boundingBoxNorm: RectF,
    val expandedRoiNorm: RectF,
    val promptPointNorm: Pair<Float, Float>,
    val confidence: Float,
    val source: PromptSource,
    val detectorDurationMs: Double,
    val promptGenDurationMs: Double,
    val trackingLabel: String,
    val sharedAcrossModels: Boolean = false,
    val roiSource: String = "AUTO_DETECTOR",
    val roiConfirmationStatus: String = "ROI_UNVERIFIED"
)

data class StageTimings(
    val t00StartRealtimeNs: Long,
    val modelInitMs: Double,
    val preprocessDecodeMs: Double,
    val detectorMs: Double,
    val promptGenerationMs: Double,
    val segmentPreprocessMs: Double,
    val segmentInferenceMs: Double,
    val maskPostprocessMs: Double,
    val contourGenerationMs: Double,
    val uiFirstFrameDrawMs: Double,
    val segmentToContourVisibleMs: Double,
    val fullTestE2eMs: Double,
    val modelReleaseMs: Double = 0.0,
    val encoderExecMs: Double? = null,
    val encoderOutputReadMs: Double? = null,
    val decoderExecMs: Double? = null,
    val decoderOutputReadMs: Double? = null
)

data class MemorySample(
    val timestampOffsetMs: Long,
    val phase: String,
    val javaHeapUsedMb: Double,
    val nativeHeapAllocatedMb: Double,
    val nativeHeapSizeMb: Double = 0.0,
    val appPssMb: Double,
    val appPrivateDirtyMb: Double = 0.0,
    val nativePrivateDirtyMb: Double = 0.0,
    val dalvikPrivateDirtyMb: Double = 0.0,
    val systemAvailMb: Double
)

data class MemoryTelemetry(
    val beforeLoad: MemorySample?,
    val afterLoad: MemorySample?,
    val beforeInference: MemorySample?,
    val duringInferencePeak: MemorySample?,
    val afterInference: MemorySample?,
    val afterRelease: MemorySample?,
    val samples: List<MemorySample>,
    val samplingIntervalMs: Int = 50,
    val batteryLevelPct: Int,
    val batteryTempCelsius: Float,
    val thermalStatus: String
)

data class ContourPoint(val x: Float, val y: Float)

data class ContourResult(
    val pointsNormalized: List<ContourPoint>,
    val pointsPixel: List<ContourPoint>,
    val perimeterPx: Double,
    val areaPx: Double,
    val maskAreaRatio: Double,
    val componentCountBeforeFilter: Int,
    val boundaryClosed: Boolean = true,
    val boundaryRoughness: Double = 0.0,
    val curvatureVariation: Double = 0.0,
    val compactness: Double = 0.0,
    val boundarySmoothness: Double = 0.0
)

data class SegmentationQualityMetrics(
    val maskAreaRatio: Double,
    val largestComponentRatio: Double,
    val promptContainment: Boolean,
    val promptDistancePx: Double,
    val contourClosure: Boolean,
    val boundaryRoughness: Double,
    val curvatureVariation: Double,
    val compactness: Double,
    val boundarySmoothness: Double,
    val referenceIou: Double? = null,
    val referenceDice: Double? = null,
    val referenceBoundaryF1: Double? = null
)

data class BitmapLifecycleEvent(
    val runId: String,
    val modelId: String,
    val stage: String,
    val owner: String,
    val width: Int,
    val height: Int,
    val config: String,
    val recycledBefore: Boolean,
    val recycledAfter: Boolean,
    val action: String,
    val note: String,
    val timestampOffsetMs: Long
)

data class NativeResourceLedgerEvent(
    val resourceId: String,
    val resourceType: String, // SESSION_OPTIONS / SESSION / TENSOR / RESULT / BITMAP
    val modelId: String,
    val modelSessionLifecycleId: String,
    val createdRunId: String,
    val releasedRunId: String?,
    val currentState: String, // ALIVE / CLOSED / RECYCLED / DOUBLE_RECYCLE_PREVENTED
    val timestampMs: Long,
    val stabilitySessionId: String = "",
    val note: String = ""
)

data class NativeResourceAudit(
    val runId: String,
    val modelId: String,
    val backend: String,
    val modelSessionLifecycleId: String,
    val stabilitySessionId: String,
    val sessionOptionsCreated: Int,
    val sessionOptionsClosed: Int,
    val sessionsCreated: Int,
    val sessionsClosed: Int,
    val inputTensorsCreated: Int,
    val inputTensorsClosed: Int,
    val resultObjectsCreated: Int,
    val resultObjectsClosed: Int,
    val tempBitmapsCreated: Int,
    val tempBitmapsRecycled: Int,
    val doubleRecyclePrevented: Int,
    val callerBitmapIntact: Boolean,
    val releaseCalled: Boolean,
    val releaseSuccess: Boolean,
    val sessionNullAfterRelease: Boolean,
    val ledgerSessionsCreatedTotal: Int,
    val ledgerSessionsClosedTotal: Int,
    val ledgerSessionsAlive: Int,
    val ledgerTensorsAlive: Int,
    val ledgerResultsAlive: Int,
    val postErrorHealth: String,
    val notes: String
)

data class MemoryStabilityRoundRecord(
    val stabilitySessionId: String,
    val modelId: String,
    val roundIndex: Int,
    val stepIndex: Int,
    val stepType: String,
    val runId: String,
    val beforeLoadPssMb: Double,
    val afterLoadPssMb: Double,
    val beforeInfPssMb: Double,
    val peakInfPssMb: Double,
    val afterInfPssMb: Double,
    val afterReleasePssMb: Double,
    val beforeLoadNativeMb: Double,
    val afterLoadNativeMb: Double,
    val beforeInfNativeMb: Double,
    val peakInfNativeMb: Double,
    val afterInfNativeMb: Double,
    val afterReleaseNativeMb: Double,
    val privateDirtyPeakMb: Double,
    val netRetentionPssMb: Double,
    val netRetentionNativeMb: Double
)

data class RawSegmentationResult(
    val probMaskWidth: Int,
    val probMaskHeight: Int,
    val probabilities: FloatArray,
    val actualBackend: String,
    val fallbackOccurred: Boolean,
    val fallbackReason: String?,
    val threadConfig: String,
    val modelInputResolution: String,
    val segmentPreprocessMs: Double,
    val segmentInferenceMs: Double,
    val roiGeometryMode: RoiGeometryMode = RoiGeometryMode.NA,
    val encoderExecMs: Double? = null,
    val encoderOutputReadMs: Double? = null,
    val decoderExecMs: Double? = null,
    val decoderOutputReadMs: Double? = null
)

data class SegmentationRequest(
    val runId: String,
    val imageBitmap: Bitmap,
    val detectorResult: DetectorResult,
    val backend: InferenceBackend,
    val cpuThreads: Int = 4,
    val roiGeometryMode: RoiGeometryMode = RoiGeometryMode.NA,
    val bitmapTracker: BitmapLifecycleTracker? = null,
    val nativeCounter: NativeResourceCounter? = null
)

interface FishSegmentationModel {
    val model: CandidateModel
    val isInitialized: Boolean
    val activeBackendLabel: String
    suspend fun initialize(
        backend: InferenceBackend,
        cpuThreads: Int = 4,
        nativeCounter: NativeResourceCounter? = null
    ): ModelInitOutcome
    suspend fun segment(request: SegmentationRequest): RawSegmentationResult
    suspend fun release(nativeCounter: NativeResourceCounter? = null): Double
    fun isNativeResourceNull(): Boolean = !isInitialized
    fun verifyHealthAfterError(): Boolean = isInitialized
}

data class ModelInitOutcome(
    val initDurationMs: Double,
    val wasColdStart: Boolean,
    val actualBackend: String,
    val fallbackOccurred: Boolean,
    val fallbackReason: String?
)

data class LoadedImageInput(
    val displayName: String,
    val sourceUriString: String,
    val bitmap: Bitmap,
    val sha256: String,
    val width: Int,
    val height: Int,
    val decodeDurationMs: Double,
    val imageSourceType: String = "CUSTOM_GALLERY"
)

data class ReferenceMaskInput(
    val width: Int,
    val height: Int,
    val binaryMask: BooleanArray
)

data class BenchmarkRunArtifacts(
    val runId: String,
    val model: CandidateModel,
    val testMode: TestMode,
    val comparisonMode: String,
    val comparisonGroupId: String,
    val matrixAdmissionStatus: String,
    val roiGeometryMode: RoiGeometryMode,
    val matrixCategory: String,
    val requestedBackend: InferenceBackend,
    val actualBackend: String,
    val fallbackOccurred: Boolean,
    val isColdModelRun: Boolean,
    val isFixedManualPrompt: Boolean,
    val status: RunStatus,
    val errorMessage: String?,
    val fullStacktrace: String?,
    val postErrorModelState: String,
    val imageSha256: String,
    val imageWidth: Int,
    val imageHeight: Int,
    val maskSha256: String,
    val modelVersion: String,
    val modelInputResolution: String,
    val threadConfig: String,
    val detectorResult: DetectorResult,
    val timings: StageTimings,
    val memory: MemoryTelemetry,
    val contour: ContourResult?,
    val qualityMetrics: SegmentationQualityMetrics?,
    val bitmapEvents: List<BitmapLifecycleEvent>,
    val nativeAudit: NativeResourceAudit,
    val ledgerEventsSnapshot: List<NativeResourceLedgerEvent>,
    val originalMaskBitmap: Bitmap?,
    val processedMaskBitmap: Bitmap?,
    val overlayBitmap: Bitmap?,
    val createdAtEpochMs: Long
)
