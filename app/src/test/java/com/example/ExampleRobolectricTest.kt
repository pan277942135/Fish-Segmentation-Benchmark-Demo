package com.example

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.net.Uri
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.hasTestTag
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollToNode
import androidx.test.core.app.ApplicationProvider
import com.example.benchmark.core.CandidateModel
import com.example.benchmark.core.ModelRegistry
import com.example.benchmark.core.RawSegmentationResult
import com.example.contour.ContourEngine
import com.example.data.BenchmarkRunEntity
import com.example.evidence.EvidenceDiskStore
import com.example.mask.MaskProcessor
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File
import java.security.MessageDigest
import java.util.zip.ZipFile

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class ExampleRobolectricTest {

    @get:Rule
    val composeRule = createAndroidComposeRule<MainActivity>()

    @Test
    fun appNameMatchesProjectIdentity() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        assertEquals("FishSeg Bench", context.getString(R.string.app_name))
    }

    @Test
    fun bundledModelAssetsMatchRegistrySha256AndSizes() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val specs = ModelRegistry.allSpecs()
        assertEquals(3, specs.size)

        specs.forEach { spec ->
            var sumBytes = 0L
            spec.assetPaths.forEach { assetPath ->
                val bytes = context.assets.open(assetPath).use { it.readBytes() }
                sumBytes += bytes.size.toLong()
                val actualSha = MessageDigest.getInstance("SHA-256")
                    .digest(bytes)
                    .joinToString("") { "%02x".format(it) }
                assertEquals("SHA-256 mismatch for $assetPath", spec.sha256ByAsset[assetPath], actualSha)
            }
            assertEquals("Total size mismatch for ${spec.model}", spec.totalSizeBytes, sumBytes)
        }
    }

    @Test
    fun maskProcessorAndContourEngineExtractClosedFishPolygonExcludingNoise() {
        val w = 120
        val h = 80
        val probs = FloatArray(w * h)

        // Draw fish-like body (ellipse + caudal tail) centered around (60, 40)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val dx = (x - 56f) / 30f
                val dy = (y - 40f) / 14f
                val inBody = (dx * dx + dy * dy) <= 1.0f
                val inTail = x in 82..102 && kotlin.math.abs(y - 40) <= (x - 80) * 0.7f
                // Separate small noise blob near top-left (like a stray finger/background artifact)
                val inNoise = x in 6..12 && y in 6..12
                probs[y * w + x] = when {
                    inBody || inTail -> 0.92f
                    inNoise -> 0.85f
                    else -> 0.02f
                }
            }
        }

        val raw = RawSegmentationResult(
            probMaskWidth = w,
            probMaskHeight = h,
            probabilities = probs,
            actualBackend = "TEST",
            fallbackOccurred = false,
            fallbackReason = null,
            threadConfig = "test",
            modelInputResolution = "120x80",
            segmentPreprocessMs = 1.0,
            segmentInferenceMs = 10.0
        )

        val processor = MaskProcessor()
        val processed = processor.process(
            raw = raw,
            targetWidth = w,
            targetHeight = h,
            promptXNorm = 0.5f,
            promptYNorm = 0.5f
        )

        assertTrue(processed.componentCountBeforeFilter >= 2)
        // Noise blob at (9,9) must be filtered out while fish center (56,40) remains true
        assertTrue(processed.binaryMask[40 * w + 56])
        assertTrue(!processed.binaryMask[9 * w + 9])

        val contour = ContourEngine().extractContour(processed)
        assertNotNull(contour)
        assertTrue(contour!!.pointsNormalized.size >= 8)
        assertTrue(contour.areaPx > 500.0)
        assertTrue(contour.perimeterPx > 80.0)
    }

    @Test
    fun evidenceSummaryExcludesFailuresFromPercentilesAndExportsValidZip() = runTest {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val store = EvidenceDiskStore(context)

        val runs = listOf(
            sampleEntity("r1", CandidateModel.MODEL_A_MAGICTOUCH, isCold = false, status = "SUCCESS", segMs = 300.0),
            sampleEntity("r2", CandidateModel.MODEL_A_MAGICTOUCH, isCold = false, status = "SUCCESS", segMs = 500.0),
            sampleEntity("r3", CandidateModel.MODEL_A_MAGICTOUCH, isCold = false, status = "TIMEOUT", segMs = 30000.0)
        )

        val summaries = EvidenceDiskStore.computeSummaries(runs)
        assertEquals(1, summaries.size)
        val s = summaries.first()
        assertEquals(3, s.totalRuns)
        assertEquals(2, s.successRuns)
        assertEquals(1, s.failedRuns)
        // Timeout 30000ms must NOT contaminate success P50/Max
        assertEquals(500.0, s.maxSegToVisibleMs, 0.1)

        val zipFile = File(context.cacheDir, "test_evidence.zip")
        val outcome = store.exportEvidenceZipToUri(Uri.fromFile(zipFile), runs)
        assertTrue(outcome.fileCount >= 8)
        assertTrue(zipFile.exists())

        ZipFile(zipFile).use { zf ->
            listOf(
                "manifest.json",
                "build_info.json",
                "apk_build_identity.json",
                "device_info.json",
                "model_registry.json",
                "benchmark_raw.csv",
                "benchmark_summary.csv",
                "memory_samples.csv",
                "errors.jsonl",
                "full_stacktrace.txt",
                "bitmap_lifecycle.csv",
                "native_resource_lifecycle.csv",
                "resource_ledger_events.json",
                "resource_ledger_events.csv",
                "model_release_report.json",
                "test_matrix_readiness.json",
                "detector_comparison.csv",
                "fixed_prompt_comparison.csv",
                "memory_stability.csv",
                "roi_geometry_comparison.csv",
                "segmentation_quality.csv",
                "test_matrix.csv",
                "checksums.sha256"
            ).forEach { entry ->
                assertNotNull("Missing ZIP entry $entry", zf.getEntry("FishSeg_Benchmark_Evidence/$entry"))
            }
            val manifestText = zf.getInputStream(zf.getEntry("FishSeg_Benchmark_Evidence/manifest.json"))
                .bufferedReader().readText()
            assertTrue(manifestText.contains("REAL_MEDIAPIPE_RUNTIME_PENDING_DEVICE"))
        }
    }

    @Test
    fun singlePageBenchmarkUiRendersCoreControlsAndLoadsSampleImage() {
        composeRule.waitForIdle()
        composeRule.onNodeWithTag("pick_photo_button").assertIsDisplayed()
        composeRule.onNodeWithTag("sample_bass_button").assertIsDisplayed()

        composeRule.onNodeWithTag("benchmark_list").performScrollToNode(hasTestTag("model_radio_model_a"))
        composeRule.onNodeWithTag("model_radio_model_a").assertIsDisplayed()
        composeRule.onNodeWithTag("benchmark_list").performScrollToNode(hasTestTag("model_radio_model_b"))
        composeRule.onNodeWithTag("model_radio_model_b").assertIsDisplayed()
        composeRule.onNodeWithTag("benchmark_list").performScrollToNode(hasTestTag("model_radio_model_c"))
        composeRule.onNodeWithTag("model_radio_model_c").assertIsDisplayed()

        composeRule.onNodeWithTag("benchmark_list").performScrollToNode(hasTestTag("sample_bass_button"))
        composeRule.onNodeWithTag("sample_bass_button").performClick()
        composeRule.waitForIdle()

        composeRule.onNodeWithTag("benchmark_list").performScrollToNode(hasTestTag("model_radio_model_b"))
        composeRule.onNodeWithTag("model_radio_model_b").performClick()
        composeRule.waitForIdle()

        composeRule.onNodeWithTag("benchmark_list").performScrollToNode(hasTestTag("start_test_button"))
        composeRule.onNodeWithTag("start_test_button").assertIsDisplayed()
    }

    private fun sampleEntity(
        id: String,
        model: CandidateModel,
        isCold: Boolean,
        status: String,
        segMs: Double
    ): BenchmarkRunEntity = BenchmarkRunEntity(
        runId = id,
        createdAtEpochMs = 1700000000000L,
        modelId = model.id,
        modelShortCode = model.shortCode,
        modelFolderName = model.folderName,
        modelVersion = "v1",
        testMode = if (isCold) "cold" else "warm",
        isColdModelRun = isCold,
        isFixedManualPrompt = false,
        requestedBackend = "cpu",
        actualBackend = "CPU",
        fallbackOccurred = false,
        status = status,
        errorMessage = if (status == "SUCCESS") null else "TIMEOUT",
        imageSha256 = "abc123",
        imageDisplayName = "bass.jpg",
        imageWidth = 800,
        imageHeight = 600,
        maskSha256 = "def456",
        modelInputResolution = "512x512",
        threadConfig = "4T",
        promptSource = "MLKIT_OBJECT_DETECTOR",
        detectorConfidence = 0.85f,
        modelInitMs = 120.0,
        preprocessDecodeMs = 15.0,
        detectorMs = 25.0,
        promptGenerationMs = 2.0,
        segmentPreprocessMs = 10.0,
        segmentInferenceMs = segMs - 40.0,
        maskPostprocessMs = 20.0,
        contourGenerationMs = 8.0,
        uiFirstFrameDrawMs = 2.0,
        segmentToContourVisibleMs = segMs,
        fullTestE2eMs = segMs + 160.0,
        modelReleaseMs = 0.0,
        encoderExecMs = null,
        encoderOutputReadMs = null,
        decoderExecMs = null,
        decoderOutputReadMs = null,
        javaHeapPeakMb = 30.0,
        nativeHeapPeakMb = 45.0,
        appPssPeakMb = 95.0,
        appPssBeforeLoadMb = 50.0,
        appPssAfterLoadMb = 80.0,
        appPssAfterReleaseMb = 0.0,
        batteryLevelPct = 90,
        batteryTempCelsius = 31.5f,
        thermalStatus = "NONE",
        contourPointCount = 42,
        contourAreaPx = 12000.0,
        contourPerimeterPx = 540.0,
        maskAreaRatio = 0.25,
        runRelativeDir = "runs/${model.folderName}/$id"
    )
}
