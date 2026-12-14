package com.example.data

import com.example.benchmark.core.BenchmarkRunArtifacts
import com.example.benchmark.core.MemorySample
import com.example.evidence.EvidenceDiskStore
import kotlinx.coroutines.flow.Flow

class BenchmarkRepository(
    private val dao: BenchmarkDao,
    private val diskStore: EvidenceDiskStore
) {
    val allRuns: Flow<List<BenchmarkRunEntity>> = dao.observeAllRuns()

    suspend fun saveRun(
        artifacts: BenchmarkRunArtifacts,
        imageDisplayName: String
    ): BenchmarkRunEntity {
        val relDir = diskStore.persistRunArtifacts(artifacts)
        val peakJava = artifacts.memory.samples.maxOfOrNull { it.javaHeapUsedMb } ?: 0.0
        val peakNative = artifacts.memory.samples.maxOfOrNull { it.nativeHeapAllocatedMb } ?: 0.0
        val peakPss = artifacts.memory.samples.maxOfOrNull { it.appPssMb } ?: 0.0

        val entity = BenchmarkRunEntity(
            runId = artifacts.runId,
            createdAtEpochMs = artifacts.createdAtEpochMs,
            modelId = artifacts.model.id,
            modelShortCode = artifacts.model.shortCode,
            modelFolderName = artifacts.model.folderName,
            modelVersion = artifacts.modelVersion,
            testMode = artifacts.testMode.id,
            isColdModelRun = artifacts.isColdModelRun,
            isFixedManualPrompt = artifacts.isFixedManualPrompt,
            requestedBackend = artifacts.requestedBackend.id,
            actualBackend = artifacts.actualBackend,
            fallbackOccurred = artifacts.fallbackOccurred,
            status = artifacts.status.name,
            errorMessage = artifacts.errorMessage,
            imageSha256 = artifacts.imageSha256,
            imageDisplayName = imageDisplayName,
            imageWidth = artifacts.imageWidth,
            imageHeight = artifacts.imageHeight,
            maskSha256 = artifacts.maskSha256,
            modelInputResolution = artifacts.modelInputResolution,
            threadConfig = artifacts.threadConfig,
            promptSource = artifacts.detectorResult.source.name,
            detectorConfidence = artifacts.detectorResult.confidence,
            modelInitMs = artifacts.timings.modelInitMs,
            preprocessDecodeMs = artifacts.timings.preprocessDecodeMs,
            detectorMs = artifacts.timings.detectorMs,
            promptGenerationMs = artifacts.timings.promptGenerationMs,
            segmentPreprocessMs = artifacts.timings.segmentPreprocessMs,
            segmentInferenceMs = artifacts.timings.segmentInferenceMs,
            maskPostprocessMs = artifacts.timings.maskPostprocessMs,
            contourGenerationMs = artifacts.timings.contourGenerationMs,
            uiFirstFrameDrawMs = artifacts.timings.uiFirstFrameDrawMs,
            segmentToContourVisibleMs = artifacts.timings.segmentToContourVisibleMs,
            fullTestE2eMs = artifacts.timings.fullTestE2eMs,
            modelReleaseMs = artifacts.timings.modelReleaseMs,
            encoderExecMs = artifacts.timings.encoderExecMs,
            encoderOutputReadMs = artifacts.timings.encoderOutputReadMs,
            decoderExecMs = artifacts.timings.decoderExecMs,
            decoderOutputReadMs = artifacts.timings.decoderOutputReadMs,
            javaHeapPeakMb = peakJava,
            nativeHeapPeakMb = peakNative,
            appPssPeakMb = peakPss,
            appPssBeforeLoadMb = artifacts.memory.beforeLoad?.appPssMb ?: 0.0,
            appPssAfterLoadMb = artifacts.memory.afterLoad?.appPssMb ?: 0.0,
            appPssAfterReleaseMb = artifacts.memory.afterRelease?.appPssMb ?: 0.0,
            batteryLevelPct = artifacts.memory.batteryLevelPct,
            batteryTempCelsius = artifacts.memory.batteryTempCelsius,
            thermalStatus = artifacts.memory.thermalStatus,
            contourPointCount = artifacts.contour?.pointsNormalized?.size ?: 0,
            contourAreaPx = artifacts.contour?.areaPx ?: 0.0,
            contourPerimeterPx = artifacts.contour?.perimeterPx ?: 0.0,
            maskAreaRatio = artifacts.contour?.maskAreaRatio ?: 0.0,
            runRelativeDir = relDir
        )
        dao.insertRun(entity)
        return entity
    }

    suspend fun recordFirstFrameDrawn(
        runId: String,
        runRelativeDir: String,
        uiDrawMs: Double,
        segToVisibleMs: Double,
        e2eMs: Double
    ) {
        dao.updateDrawObservation(runId, uiDrawMs, segToVisibleMs, e2eMs)
        diskStore.updateTimingJsonDrawObservation(runRelativeDir, uiDrawMs, segToVisibleMs, e2eMs)
    }

    suspend fun recordModelRelease(
        runId: String,
        runRelativeDir: String,
        releaseMs: Double,
        afterReleaseSample: MemorySample
    ) {
        dao.updateReleaseMetrics(runId, releaseMs, afterReleaseSample.appPssMb)
        diskStore.updateMemoryAndTimingRelease(runRelativeDir, releaseMs, afterReleaseSample)
    }

    suspend fun getAllRunsChronological(): List<BenchmarkRunEntity> =
        dao.getAllRunsChronological()

    suspend fun clearAll() {
        dao.deleteAllRuns()
        diskStore.clearAllArtifacts()
    }
}
