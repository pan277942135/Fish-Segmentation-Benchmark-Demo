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
    BATCH("batch", "批量多图", "依次对多张选定鱼获照片执行独立推理")
}

enum class InferenceBackend(val id: String, val label: String) {
    CPU("cpu", "CPU 基线"),
    GPU("gpu", "GPU / Delegate"),
    NNAPI("nnapi", "NNAPI 加速")
}

enum class RunStatus {
    SUCCESS,
    TIMEOUT,
    ERROR,
    MODEL_BLOCKED
}

enum class PromptSource {
    MLKIT_OBJECT_DETECTOR,
    CONTRAST_SALIENCY_FALLBACK,
    FIXED_MANUAL_PROMPT
}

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
    val boundingBoxNorm: RectF,
    val expandedRoiNorm: RectF,
    val promptPointNorm: Pair<Float, Float>,
    val confidence: Float,
    val source: PromptSource,
    val detectorDurationMs: Double,
    val promptGenDurationMs: Double,
    val trackingLabel: String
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
    // EdgeSAM detailed breakdown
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
    val appPssMb: Double,
    val systemAvailMb: Double
)

data class MemoryTelemetry(
    val beforeLoad: MemorySample?,
    val afterLoad: MemorySample?,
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
    val componentCountBeforeFilter: Int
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
    val encoderExecMs: Double? = null,
    val encoderOutputReadMs: Double? = null,
    val decoderExecMs: Double? = null,
    val decoderOutputReadMs: Double? = null
)

data class SegmentationRequest(
    val imageBitmap: Bitmap,
    val detectorResult: DetectorResult,
    val backend: InferenceBackend,
    val cpuThreads: Int = 4
)

interface FishSegmentationModel {
    val model: CandidateModel
    val isInitialized: Boolean
    val activeBackendLabel: String
    suspend fun initialize(backend: InferenceBackend, cpuThreads: Int = 4): ModelInitOutcome
    suspend fun segment(request: SegmentationRequest): RawSegmentationResult
    suspend fun release(): Double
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
    val decodeDurationMs: Double
)

data class BenchmarkRunArtifacts(
    val runId: String,
    val model: CandidateModel,
    val testMode: TestMode,
    val requestedBackend: InferenceBackend,
    val actualBackend: String,
    val fallbackOccurred: Boolean,
    val isColdModelRun: Boolean,
    val isFixedManualPrompt: Boolean,
    val status: RunStatus,
    val errorMessage: String?,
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
    val originalMaskBitmap: Bitmap?,
    val processedMaskBitmap: Bitmap?,
    val overlayBitmap: Bitmap?,
    val createdAtEpochMs: Long
)
