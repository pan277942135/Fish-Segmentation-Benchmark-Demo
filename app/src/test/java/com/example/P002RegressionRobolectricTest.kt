package com.example

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.net.Uri
import androidx.test.core.app.ApplicationProvider
import com.example.benchmark.core.BenchmarkOrchestrator
import com.example.benchmark.core.CandidateModel
import com.example.benchmark.core.ComparisonProtocol
import com.example.benchmark.core.FishSegmentationModel
import com.example.benchmark.core.InferenceBackend
import com.example.benchmark.core.LoadedImageInput
import com.example.benchmark.core.ModelInitOutcome
import com.example.benchmark.core.NativeResourceCounter
import com.example.benchmark.core.PromptSource
import com.example.benchmark.core.QualityMetricsCalculator
import com.example.benchmark.core.RawSegmentationResult
import com.example.benchmark.core.ReferenceMaskInput
import com.example.benchmark.core.RoiGeometryMode
import com.example.benchmark.core.RunStatus
import com.example.benchmark.core.SegmentationRequest
import com.example.benchmark.core.TelemetryMonitor
import com.example.benchmark.core.TestMode
import com.example.contour.ContourEngine
import com.example.data.BenchmarkDatabase
import com.example.data.BenchmarkRepository
import com.example.detector.FishDetectorEngine
import com.example.evidence.EvidenceDiskStore
import com.example.mask.MaskProcessor
import com.example.models.magictouch.MagicTouchMaskData
import com.example.models.magictouch.MagicTouchRunner
import com.example.models.magictouch.MagicTouchV2Model
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File
import java.util.zip.ZipFile

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [36])
class P002RegressionRobolectricTest {

    /**
     * Faithfully replicates MediaPipe MPImage(Bitmap).close() behavior where closing MPImage
     * recycles the wrapped Bitmap directly.
     */
    private class SimulatingMpImageCloseMagicTouchRunner : MagicTouchRunner {
        private var initialized = false

        override val isReady: Boolean
            get() = initialized

        override fun initialize(backend: InferenceBackend, fallbackLog: MutableList<String>): String {
            initialized = true
            return "MediaPipe_CPU_TEST_RUNNER"
        }

        override fun segmentIsolated(
            isolatedInputBitmap: Bitmap,
            promptXNorm: Float,
            promptYNorm: Float
        ): MagicTouchMaskData {
            assertFalse("Isolated bitmap should not be recycled on entry", isolatedInputBitmap.isRecycled)
            val mw = 128
            val mh = 128
            val probs = FloatArray(mw * mh)
            val cx = promptXNorm * mw
            val cy = promptYNorm * mh
            for (y in 0 until mh) {
                for (x in 0 until mw) {
                    val dx = (x - cx) / 28f
                    val dy = (y - cy) / 14f
                    probs[y * mw + x] = if (dx * dx + dy * dy <= 1f) 0.94f else 0.03f
                }
            }
            // Simulate MPImage.close() recycling the bitmap passed to BitmapImageBuilder
            isolatedInputBitmap.recycle()
            return MagicTouchMaskData(mw, mh, probs, segmentInferenceMs = 18.5)
        }

        override fun release() {
            initialized = false
        }
    }

    private class FakeControlledSegModel(
        override val model: CandidateModel,
        private val throwOnSegment: Throwable? = null,
        private val hangLatch: CompletableDeferred<Unit>? = null
    ) : FishSegmentationModel {
        private var initialized = false
        private var healthy = true

        override val isInitialized: Boolean
            get() = initialized

        override val activeBackendLabel: String
            get() = if (initialized) "FAKE_CPU" else "UNLOADED"

        override suspend fun initialize(
            backend: InferenceBackend,
            cpuThreads: Int,
            nativeCounter: NativeResourceCounter?
        ): ModelInitOutcome {
            val wasCold = !initialized
            initialized = true
            healthy = true
            if (wasCold) nativeCounter?.sessionsCreated?.incrementAndGet()
            return ModelInitOutcome(4.0, wasCold, "FAKE_CPU", false, null)
        }

        override suspend fun segment(request: SegmentationRequest): RawSegmentationResult {
            hangLatch?.await()
            if (throwOnSegment != null) {
                healthy = false
                throw throwOnSegment
            }
            val mw = 64
            val mh = 64
            val probs = FloatArray(mw * mh)
            for (y in 0 until mh) {
                for (x in 0 until mw) {
                    val dx = (x - 32f) / 16f
                    val dy = (y - 32f) / 10f
                    probs[y * mw + x] = if (dx * dx + dy * dy <= 1f) 0.9f else 0.02f
                }
            }
            return RawSegmentationResult(
                probMaskWidth = mw,
                probMaskHeight = mh,
                probabilities = probs,
                actualBackend = "FAKE_CPU",
                fallbackOccurred = false,
                fallbackReason = null,
                threadConfig = "intraOp=${request.cpuThreads}",
                modelInputResolution = "64x64",
                segmentPreprocessMs = 1.0,
                segmentInferenceMs = 5.0,
                roiGeometryMode = request.roiGeometryMode
            )
        }

        override suspend fun release(nativeCounter: NativeResourceCounter?): Double {
            nativeCounter?.releaseCalled?.set(true)
            if (initialized) {
                nativeCounter?.sessionsClosed?.incrementAndGet()
            }
            initialized = false
            healthy = true
            nativeCounter?.releaseSuccess?.set(true)
            return 2.0
        }

        override fun verifyHealthAfterError(): Boolean = healthy && initialized
    }

    private fun createFishTestImage(w: Int, h: Int, tag: String): LoadedImageInput {
        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val c = Canvas(bmp)
        c.drawColor(Color.rgb(220, 226, 232))
        val paint = Paint().apply { color = Color.rgb(35, 85, 130) }
        c.drawOval(w * 0.20f, h * 0.30f, w * 0.80f, h * 0.70f, paint)
        return LoadedImageInput(
            displayName = "fish_${w}x${h}_$tag.jpg",
            sourceUriString = "test://$tag",
            bitmap = bmp,
            sha256 = "sha_${w}_${h}_$tag",
            width = w,
            height = h,
            decodeDurationMs = 5.0
        )
    }

    @Test
    fun modelABitmapLifecycleRegressionNineRunsThreeResolutionsPass() = runBlocking {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val diskStore = EvidenceDiskStore(context)
        diskStore.clearAllArtifacts()

        val modelA = MagicTouchV2Model(context, SimulatingMpImageCloseMagicTouchRunner())
        val orchestrator = BenchmarkOrchestrator(
            telemetry = TelemetryMonitor(context),
            detectorEngine = FishDetectorEngine(),
            maskProcessor = MaskProcessor(),
            contourEngine = ContourEngine(),
            diskStore = diskStore,
            engines = mapOf(
                CandidateModel.MODEL_A_MAGICTOUCH to modelA,
                CandidateModel.MODEL_B_EDGESAM to FakeControlledSegModel(CandidateModel.MODEL_B_EDGESAM),
                CandidateModel.MODEL_C_U2NETP to FakeControlledSegModel(CandidateModel.MODEL_C_U2NETP)
            )
        )

        val resolutions = listOf(1080 to 1440, 1600 to 1195, 640 to 427)
        var passCount = 0

        resolutions.forEachIndexed { idx, (w, h) ->
            val input = createFishTestImage(w, h, "r$idx")
            repeat(3) { runIdx ->
                val art = orchestrator.executeSingleRun(
                    image = input,
                    targetModel = CandidateModel.MODEL_A_MAGICTOUCH,
                    testMode = TestMode.WARM,
                    requestedBackend = InferenceBackend.CPU,
                    comparisonMode = ComparisonProtocol.FIXED_PROMPT_CONTROL.id,
                    fixedManualPointNorm = Pair(0.50f, 0.50f),
                    fixedManualRoiNorm = null
                )
                assertEquals(RunStatus.SUCCESS, art.status)
                assertNull(art.errorMessage)
                assertFalse("Caller bitmap must NOT be recycled (run=$runIdx ${w}x${h})", input.bitmap.isRecycled)
                assertNotNull(art.originalMaskBitmap)
                assertNotNull(art.processedMaskBitmap)
                assertNotNull(art.overlayBitmap)
                assertNotNull(art.contour)
                assertTrue(art.timings.segmentInferenceMs > 0.0)
                assertTrue(art.nativeAudit.callerBitmapIntact)
                assertTrue(art.nativeAudit.doubleRecyclePrevented >= 1)

                val relDir = diskStore.persistRunArtifacts(art)
                val runDir = File(File(context.filesDir, "evidence_store"), relDir)
                assertTrue(File(runDir, "original_mask.png").length() > 0L)
                assertTrue(File(runDir, "processed_mask.png").length() > 0L)
                assertTrue(File(runDir, "contour.json").length() > 0L)
                assertTrue(File(runDir, "contour_overlay.png").length() > 0L)
                assertTrue(File(runDir, "bitmap_lifecycle.json").length() > 0L)
                passCount++
            }
        }
        assertEquals(9, passCount)
    }

    @Test
    fun orchestratorPropagatesCancellationAndCapturesStacktraceOnError() = runBlocking {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val diskStore = EvidenceDiskStore(context)
        val latch = CompletableDeferred<Unit>()

        val cancelOrchestrator = BenchmarkOrchestrator(
            telemetry = TelemetryMonitor(context),
            detectorEngine = FishDetectorEngine(),
            maskProcessor = MaskProcessor(),
            contourEngine = ContourEngine(),
            diskStore = diskStore,
            engines = mapOf(
                CandidateModel.MODEL_A_MAGICTOUCH to FakeControlledSegModel(CandidateModel.MODEL_A_MAGICTOUCH, hangLatch = latch),
                CandidateModel.MODEL_B_EDGESAM to FakeControlledSegModel(CandidateModel.MODEL_B_EDGESAM),
                CandidateModel.MODEL_C_U2NETP to FakeControlledSegModel(CandidateModel.MODEL_C_U2NETP)
            )
        )

        val img = createFishTestImage(320, 240, "cancel")
        var caughtCancel = false
        val job = launch {
            try {
                cancelOrchestrator.executeSingleRun(
                    image = img,
                    targetModel = CandidateModel.MODEL_A_MAGICTOUCH,
                    testMode = TestMode.SINGLE,
                    requestedBackend = InferenceBackend.CPU,
                    comparisonMode = ComparisonProtocol.FIXED_PROMPT_CONTROL.id,
                    fixedManualPointNorm = Pair(0.5f, 0.5f)
                )
            } catch (_: CancellationException) {
                caughtCancel = true
            }
        }
        kotlinx.coroutines.yield()
        job.cancel()
        job.join()
        assertTrue("CancellationException must propagate instead of being swallowed", caughtCancel)

        val errOrchestrator = BenchmarkOrchestrator(
            telemetry = TelemetryMonitor(context),
            detectorEngine = FishDetectorEngine(),
            maskProcessor = MaskProcessor(),
            contourEngine = ContourEngine(),
            diskStore = diskStore,
            engines = mapOf(
                CandidateModel.MODEL_A_MAGICTOUCH to FakeControlledSegModel(
                    CandidateModel.MODEL_A_MAGICTOUCH,
                    throwOnSegment = IllegalStateException("Simulated native failure")
                ),
                CandidateModel.MODEL_B_EDGESAM to FakeControlledSegModel(CandidateModel.MODEL_B_EDGESAM),
                CandidateModel.MODEL_C_U2NETP to FakeControlledSegModel(CandidateModel.MODEL_C_U2NETP)
            )
        )

        val errArt = errOrchestrator.executeSingleRun(
            image = img,
            targetModel = CandidateModel.MODEL_A_MAGICTOUCH,
            testMode = TestMode.WARM,
            requestedBackend = InferenceBackend.CPU,
            comparisonMode = ComparisonProtocol.FIXED_PROMPT_CONTROL.id,
            fixedManualPointNorm = Pair(0.5f, 0.5f)
        )
        assertEquals(RunStatus.ERROR, errArt.status)
        assertNotNull(errArt.fullStacktrace)
        assertTrue(errArt.fullStacktrace!!.contains("IllegalStateException"))
        assertEquals("RELEASED_AFTER_ERROR", errArt.postErrorModelState)
        assertNull("Unhealthy model must be released cleanly after error", errOrchestrator.loadedModel())
    }

    @Test
    fun sixMemoryCheckpointsAndThreeRoundStabilityRecordsPass() = runBlocking {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val db = BenchmarkDatabase.getInstance(context)
        val diskStore = EvidenceDiskStore(context)
        diskStore.clearAllArtifacts()
        db.benchmarkDao().deleteAllRuns()
        val repo = BenchmarkRepository(db.benchmarkDao(), diskStore)

        val orchestrator = BenchmarkOrchestrator(
            telemetry = TelemetryMonitor(context),
            detectorEngine = FishDetectorEngine(),
            maskProcessor = MaskProcessor(),
            contourEngine = ContourEngine(),
            diskStore = diskStore,
            engines = mapOf(
                CandidateModel.MODEL_A_MAGICTOUCH to FakeControlledSegModel(CandidateModel.MODEL_A_MAGICTOUCH),
                CandidateModel.MODEL_B_EDGESAM to FakeControlledSegModel(CandidateModel.MODEL_B_EDGESAM),
                CandidateModel.MODEL_C_U2NETP to FakeControlledSegModel(CandidateModel.MODEL_C_U2NETP)
            )
        )

        val img = createFishTestImage(320, 240, "stability")
        var stepCount = 0
        for (round in 1..3) {
            orchestrator.runMemoryStabilityRound(
                stabilitySessionId = "stab_test",
                roundIndex = round,
                image = img,
                targetModel = CandidateModel.MODEL_B_EDGESAM,
                requestedBackend = InferenceBackend.CPU,
                fixedPointNorm = Pair(0.5f, 0.5f),
                fixedRoiNorm = null,
                cpuThreads = 4
            ) { art, rec ->
                stepCount++
                assertNotNull(art.memory.beforeLoad)
                assertNotNull(art.memory.afterLoad)
                assertNotNull(art.memory.beforeInference)
                assertNotNull(art.memory.duringInferencePeak)
                assertNotNull(art.memory.afterInference)
                if (rec.stepType == "POST_RELEASE_RELOAD_COLD" || rec.stepType == "WARM_10") {
                    assertNotNull(art.memory.afterRelease)
                    assertTrue(art.nativeAudit.releaseCalled)
                    assertTrue(art.nativeAudit.sessionNullAfterRelease)
                }
                repo.saveRun(art, img.displayName, rec)
            }
        }
        // 3 rounds * (1 Cold + 10 Warm + 1 Post-Release Cold) = 36 steps
        assertEquals(36, stepCount)

        val zipFile = File(context.cacheDir, "stability_evidence.zip")
        val allRuns = repo.getAllRunsChronological()
        diskStore.exportEvidenceZipToUri(Uri.fromFile(zipFile), allRuns)
        ZipFile(zipFile).use { zf ->
            val stabilityCsv = zf.getInputStream(zf.getEntry("FishSeg_Benchmark_Evidence/memory_stability.csv"))
                .bufferedReader().readText()
            assertTrue(stabilityCsv.contains("POST_RELEASE_RELOAD_COLD"))
            val releaseJson = zf.getInputStream(zf.getEntry("FishSeg_Benchmark_Evidence/model_release_report.json"))
                .bufferedReader().readText()
            assertTrue(releaseJson.contains("\"all_released_sessions_null\""))
        }
    }

    @Test
    fun qualityMetricsAndDetectorFallbackAreHonestAndNonFabricated() = runTest {
        val w = 100
        val h = 100
        val probs = FloatArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            if (x in 25..75 && y in 30..70) 0.9f else 0.02f
        }
        val raw = RawSegmentationResult(w, h, probs, "TEST", false, null, "4T", "100x100", 1.0, 2.0)
        val processed = MaskProcessor().process(raw, w, h, 0.5f, 0.5f)
        val contour = ContourEngine().extractContour(processed)
        assertNotNull(contour)

        // Without reference mask: IoU/Dice/Boundary-F1 MUST be null (never fabricated)
        val noRefMetrics = QualityMetricsCalculator.compute(processed, contour, 0.5f, 0.5f, null)
        assertNull(noRefMetrics.referenceIou)
        assertNull(noRefMetrics.referenceDice)
        assertNull(noRefMetrics.referenceBoundaryF1)
        assertTrue(noRefMetrics.promptContainment)
        assertTrue(noRefMetrics.contourClosure)
        assertTrue(noRefMetrics.largestComponentRatio > 0.9)
        assertTrue(noRefMetrics.boundarySmoothness > 0.3)

        // With explicit real reference mask: IoU & Dice computed accurately
        val ref = ReferenceMaskInput(w, h, processed.binaryMask.copyOf())
        val withRefMetrics = QualityMetricsCalculator.compute(processed, contour, 0.5f, 0.5f, ref)
        assertEquals(1.0, withRefMetrics.referenceIou!!, 0.001)
        assertEquals(1.0, withRefMetrics.referenceDice!!, 0.001)

        // Detector fallback check in Robolectric: must report DETECTOR_FALLBACK, never MLKIT_OBJECT_DETECTOR
        val img = createFishTestImage(160, 120, "det")
        val det = FishDetectorEngine().detectAutoOnce(img.bitmap, sharedAcrossModels = true)
        assertEquals(PromptSource.DETECTOR_FALLBACK, det.source)
        assertEquals("DETECTOR_FALLBACK", det.detectorStatus)
        assertNotNull(det.fallbackReason)
        assertTrue(det.sharedAcrossModels)
    }
}
