package com.example.data

import androidx.room.Entity
import androidx.room.PrimaryKey

@Entity(tableName = "benchmark_runs")
data class BenchmarkRunEntity(
    @PrimaryKey val runId: String,
    val createdAtEpochMs: Long,
    val modelId: String,
    val modelShortCode: String,
    val modelFolderName: String,
    val modelVersion: String,
    val testMode: String,
    val isColdModelRun: Boolean,
    val isFixedManualPrompt: Boolean,
    val requestedBackend: String,
    val actualBackend: String,
    val fallbackOccurred: Boolean,
    val status: String,
    val errorMessage: String?,
    val imageSha256: String,
    val imageDisplayName: String,
    val imageWidth: Int,
    val imageHeight: Int,
    val maskSha256: String,
    val modelInputResolution: String,
    val threadConfig: String,
    val promptSource: String,
    val detectorConfidence: Float,
    // Timings in milliseconds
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
    val modelReleaseMs: Double,
    val encoderExecMs: Double?,
    val encoderOutputReadMs: Double?,
    val decoderExecMs: Double?,
    val decoderOutputReadMs: Double?,
    // Memory & thermal metrics
    val javaHeapPeakMb: Double,
    val nativeHeapPeakMb: Double,
    val appPssPeakMb: Double,
    val appPssBeforeLoadMb: Double,
    val appPssAfterLoadMb: Double,
    val appPssAfterReleaseMb: Double,
    val batteryLevelPct: Int,
    val batteryTempCelsius: Float,
    val thermalStatus: String,
    // Contour metrics
    val contourPointCount: Int,
    val contourAreaPx: Double,
    val contourPerimeterPx: Double,
    val maskAreaRatio: Double,
    // Disk paths relative to filesDir/evidence_store
    val runRelativeDir: String
)

data class ModelAggregateStats(
    val modelId: String,
    val modelShortCode: String,
    val isColdModelRun: Boolean,
    val requestedBackend: String,
    val totalRuns: Int,
    val successRuns: Int,
    val failedRuns: Int,
    val p50SegToVisibleMs: Double,
    val p90SegToVisibleMs: Double,
    val meanSegToVisibleMs: Double,
    val maxSegToVisibleMs: Double,
    val p50E2eMs: Double,
    val p90E2eMs: Double,
    val meanInitMs: Double,
    val peakPssMb: Double
)
