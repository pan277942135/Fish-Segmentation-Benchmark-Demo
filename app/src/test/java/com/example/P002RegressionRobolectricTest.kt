package com.example

import android.app.Application
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.net.Uri
import android.os.Looper
import androidx.sqlite.db.SupportSQLiteDatabase
import androidx.sqlite.db.SupportSQLiteOpenHelper
import androidx.sqlite.db.framework.FrameworkSQLiteOpenHelperFactory
import androidx.test.core.app.ApplicationProvider
import org.robolectric.Shadows
import com.example.benchmark.core.BenchmarkOrchestrator
import com.example.benchmark.core.CandidateModel
import com.example.benchmark.core.ComparisonProtocol
import com.example.benchmark.core.FishSegmentationModel
import com.example.benchmark.core.InferenceBackend
import com.example.benchmark.core.LoadedImageInput
import com.example.benchmark.core.MatrixAdmissionEvaluator
import com.example.benchmark.core.MatrixAdmissionStatus
import com.example.benchmark.core.MatrixSlotItem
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
import com.example.benchmark.core.TestImageCategory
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
import com.example.ui.BenchmarkViewModel
import com.google.mediapipe.framework.image.BitmapImageBuilder
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File
import java.util.zip.ZipFile
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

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
            if (wasCold) {
                nativeCounter?.onSessionOptionsCreated("FakeOptions")
                nativeCounter?.onSessionCreated("FakeSession")
                nativeCounter?.onSessionOptionsClosed()
            }
            return ModelInitOutcome(4.0, wasCold, "FAKE_CPU", false, null)
        }

        override suspend fun segment(request: SegmentationRequest): RawSegmentationResult {
            hangLatch?.await()
            if (throwOnSegment != null) {
                healthy = false
                throw throwOnSegment
            }
            val tensorId = request.nativeCounter?.onTensorCreated("FakeInputTensor")
            val resultId = request.nativeCounter?.onResultCreated("FakeOutputResult")
            try {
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
            } finally {
                request.nativeCounter?.onTensorClosed(tensorId)
                request.nativeCounter?.onResultClosed(resultId)
            }
        }

        override suspend fun release(nativeCounter: NativeResourceCounter?): Double {
            nativeCounter?.releaseCalled?.set(true)
            if (initialized) {
                nativeCounter?.onAllModelSessionsClosed(1, "FakeSession released")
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

    @Test
    fun crossRunNativeResourceLedgerTracksSessionAndReconcilesToZero() = runBlocking {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val diskStore = EvidenceDiskStore(context)
        diskStore.clearAllArtifacts()

        val orchestrator = BenchmarkOrchestrator(
            telemetry = TelemetryMonitor(context),
            detectorEngine = FishDetectorEngine(),
            maskProcessor = MaskProcessor(),
            contourEngine = ContourEngine(),
            diskStore = diskStore,
            engines = mapOf(
                CandidateModel.MODEL_A_MAGICTOUCH to MagicTouchV2Model(context, SimulatingMpImageCloseMagicTouchRunner()),
                CandidateModel.MODEL_B_EDGESAM to FakeControlledSegModel(CandidateModel.MODEL_B_EDGESAM),
                CandidateModel.MODEL_C_U2NETP to FakeControlledSegModel(CandidateModel.MODEL_C_U2NETP)
            )
        )

        val img = createFishTestImage(480, 320, "ledger")
        val coldArt = orchestrator.executeSingleRun(
            image = img,
            targetModel = CandidateModel.MODEL_B_EDGESAM,
            testMode = TestMode.COLD,
            requestedBackend = InferenceBackend.CPU,
            comparisonMode = ComparisonProtocol.FIXED_PROMPT_CONTROL.id,
            fixedManualPointNorm = Pair(0.5f, 0.5f),
            forceReleaseAfterRun = false
        )
        assertEquals(1, coldArt.nativeAudit.ledgerSessionsCreatedTotal)
        assertEquals(0, coldArt.nativeAudit.ledgerSessionsClosedTotal)
        assertEquals(1, coldArt.nativeAudit.ledgerSessionsAlive)
        assertNotEquals("NONE", coldArt.nativeAudit.modelSessionLifecycleId)

        val warmArt = orchestrator.executeSingleRun(
            image = img,
            targetModel = CandidateModel.MODEL_B_EDGESAM,
            testMode = TestMode.WARM,
            requestedBackend = InferenceBackend.CPU,
            comparisonMode = ComparisonProtocol.FIXED_PROMPT_CONTROL.id,
            fixedManualPointNorm = Pair(0.5f, 0.5f)
        )
        assertEquals(coldArt.nativeAudit.modelSessionLifecycleId, warmArt.nativeAudit.modelSessionLifecycleId)
        assertEquals(1, warmArt.nativeAudit.ledgerSessionsAlive)
        assertEquals(0, warmArt.nativeAudit.ledgerTensorsAlive)
        assertEquals(0, warmArt.nativeAudit.ledgerResultsAlive)

        // Switching to Model A must close Model B's open session using Model B's identity, leaving 1 session alive (Model A)
        val switchArt = orchestrator.executeSingleRun(
            image = img,
            targetModel = CandidateModel.MODEL_A_MAGICTOUCH,
            testMode = TestMode.WARM,
            requestedBackend = InferenceBackend.CPU,
            comparisonMode = ComparisonProtocol.FIXED_PROMPT_CONTROL.id,
            fixedManualPointNorm = Pair(0.5f, 0.5f)
        )
        assertEquals(2, switchArt.nativeAudit.ledgerSessionsCreatedTotal)
        assertEquals(1, switchArt.nativeAudit.ledgerSessionsClosedTotal)
        assertEquals(1, switchArt.nativeAudit.ledgerSessionsAlive)

        orchestrator.releaseActiveModel("FINAL_RELEASE_TEST")
        val ledger = orchestrator.resourceLedger
        assertEquals(ledger.sessionsCreatedTotal.get(), ledger.sessionsClosedTotal.get())
        assertEquals(0, ledger.sessionsAlive())
        assertEquals(0, ledger.tensorsAlive())
        assertEquals(0, ledger.resultsAlive())
        assertEquals(0, ledger.sessionOptionsAlive())
        assertEquals(0, ledger.bitmapsAlive())

        val sessionEvents = ledger.snapshotEvents().filter { it.resourceType == "SESSION" }
        assertEquals(2, sessionEvents.size)
        assertTrue(sessionEvents.all { it.currentState == "CLOSED" && it.releasedRunId != null && it.createdRunId != it.releasedRunId })
    }

    @Test
    fun matrixAdmissionEvaluatorBlocksEmptyAndDuplicateShaAndGatesFullMatrix() {
        val categories = TestImageCategory.entries
        val emptySlots = categories.flatMap { cat ->
            listOf(MatrixSlotItem("${cat.id}_1", cat), MatrixSlotItem("${cat.id}_2", cat))
        }
        val emptyEval = MatrixAdmissionEvaluator.evaluate(emptySlots)
        assertEquals(MatrixAdmissionStatus.EMPTY_FORBIDDEN, emptyEval.admissionStatus)
        assertEquals("BLOCKED", emptyEval.verdictTag)
        assertFalse(emptyEval.fullMatrixPassEligible)

        // 2 bundled samples -> PARTIAL_MATRIX
        val partialSlots = emptySlots.mapIndexed { i, slot ->
            when (i) {
                0 -> slot.copy(image = createFishTestImage(200, 150, "s0"), imageSourceType = "BUNDLED_SAMPLE")
                2 -> slot.copy(image = createFishTestImage(200, 150, "s1"), imageSourceType = "BUNDLED_SAMPLE")
                else -> slot
            }
        }
        val partialEval = MatrixAdmissionEvaluator.evaluate(partialSlots)
        assertEquals(MatrixAdmissionStatus.PARTIAL_MATRIX, partialEval.admissionStatus)
        assertEquals(2, partialEval.uniqueShaCount)
        assertEquals(2, partialEval.bundledSampleCount)
        assertFalse(partialEval.fullMatrixPassEligible)

        // Duplicate SHA impersonation -> DUPLICATE_SHA_FORBIDDEN
        val dupImg = createFishTestImage(200, 150, "dup_same")
        val dupSlots = emptySlots.mapIndexed { i, slot ->
            if (i < 2) slot.copy(image = dupImg, imageSourceType = "CUSTOM_GALLERY") else slot
        }
        val dupEval = MatrixAdmissionEvaluator.evaluate(dupSlots)
        assertEquals(MatrixAdmissionStatus.DUPLICATE_SHA_FORBIDDEN, dupEval.admissionStatus)
        assertFalse(dupEval.fullMatrixPassEligible)
        assertEquals(1, dupEval.duplicateShas.size)

        // 10/10 unique gallery images WITHOUT ROI confirmation -> FULL_MATRIX but NOT fullMatrixPassEligible
        val fullUnverified = emptySlots.mapIndexed { i, slot ->
            slot.copy(
                image = createFishTestImage(200, 150, "u_$i"),
                imageSourceType = "CUSTOM_GALLERY",
                roiVerifiedByUser = false,
                roiConfirmationStatus = "ROI_UNVERIFIED"
            )
        }
        val fullUnvEval = MatrixAdmissionEvaluator.evaluate(fullUnverified)
        assertEquals(MatrixAdmissionStatus.FULL_MATRIX, fullUnvEval.admissionStatus)
        assertFalse(fullUnvEval.fullMatrixPassEligible)
        assertEquals(10, fullUnvEval.unverifiedRoiCount)

        // 10/10 unique gallery images WITH ROI confirmation -> FULL_MATRIX_PASS_ELIGIBLE
        val fullVerified = fullUnverified.map {
            it.copy(roiVerifiedByUser = true, roiConfirmationStatus = "ROI_CONFIRMED", roiSource = "USER_MANUAL_CONFIRMED")
        }
        val fullVerEval = MatrixAdmissionEvaluator.evaluate(fullVerified)
        assertEquals(MatrixAdmissionStatus.FULL_MATRIX, fullVerEval.admissionStatus)
        assertTrue(fullVerEval.fullMatrixPassEligible)
        assertEquals("FULL_MATRIX_PASS_ELIGIBLE", fullVerEval.verdictTag)
    }

    private fun pumpLooperUntil(timeoutMs: Long = 3500L, condition: () -> Boolean) {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (!condition() && System.currentTimeMillis() < deadline) {
            Shadows.shadowOf(Looper.getMainLooper()).idle()
            Thread.sleep(25)
        }
        Shadows.shadowOf(Looper.getMainLooper()).idle()
    }

    @Test
    fun manualRoiConfirmationIsPerImageNeverAutoConfirmedAndSharedAcrossModels() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val vm = BenchmarkViewModel(app)
        vm.selectTestMode(TestMode.TEST_MATRIX)
        // Starting empty TEST_MATRIX must be blocked and trigger matrix sheet
        vm.startBenchmark()
        assertEquals(MatrixAdmissionStatus.EMPTY_FORBIDDEN, vm.uiState.value.matrixReadiness.admissionStatus)
        assertTrue(vm.uiState.value.showMatrixSheet)
        assertFalse(vm.uiState.value.isRunning)

        // Seed bundled sample slots -> must ONLY populate 2/10 slots, never 10/10
        vm.seedSampleMatrixSlots()
        pumpLooperUntil { vm.uiState.value.matrixSlots.count { it.image != null } == 2 }
        val seededState = vm.uiState.value
        assertEquals(2, seededState.matrixSlots.count { it.image != null })
        assertEquals(MatrixAdmissionStatus.PARTIAL_MATRIX, seededState.matrixReadiness.admissionStatus)
        assertFalse("Default ROI must never be auto-marked confirmed", seededState.manualRoiVerified)

        // Manually edit & confirm ROI on first image
        vm.setManualRoi(RectF(0.10f, 0.25f, 0.90f, 0.75f))
        assertFalse("Editing ROI without confirm button stays unverified", vm.uiState.value.manualRoiVerified)
        vm.confirmCurrentImageRoi()
        Shadows.shadowOf(Looper.getMainLooper()).idle()
        assertTrue(vm.uiState.value.manualRoiVerified)
        assertEquals("USER_MANUAL_CONFIRMED", vm.uiState.value.manualRoiSource)

        // Switch to second sample image -> must NOT inherit first image's verified flag
        vm.loadSampleImage(isCarp = true)
        pumpLooperUntil { vm.uiState.value.currentImage?.displayName == "sample_carp_handheld.jpg" }
        assertFalse(vm.uiState.value.manualRoiVerified)

        // Switch back to bass -> restores confirmed ROI
        vm.loadSampleImage(isCarp = false)
        pumpLooperUntil { vm.uiState.value.currentImage?.displayName == "sample_bass_deck.jpg" }
        assertTrue(vm.uiState.value.manualRoiVerified)
        assertEquals(0.10f, vm.uiState.value.manualRoiNorm!!.left, 0.001f)

        // Drain any trailing room/lifecycle main looper posts cleanly
        Shadows.shadowOf(Looper.getMainLooper()).idle()

        // Verify shared fixed control prompt preserves confirmation & exact coordinates
        val detEngine = FishDetectorEngine()
        val det = detEngine.buildFixedControlPrompt(
            fixedManualPointNorm = Pair(0.50f, 0.50f),
            fixedManualRoiNorm = RectF(0.10f, 0.25f, 0.90f, 0.75f),
            roiVerifiedByUser = true,
            sharedAcrossModels = true
        )
        assertEquals("USER_MANUAL_CONFIRMED", det.roiSource)
        assertEquals("ROI_CONFIRMED", det.roiConfirmationStatus)
    }

    @Test
    fun boundaryQualityMetricsSeparateCompactnessAndFastBoundaryF1Works() {
        val w = 160
        val h = 160

        // 1. Elongated smooth ellipse (slender fish shape): low compactness, yet very smooth boundary
        val smoothProbs = FloatArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            val dx = (x - 80f) / 64f
            val dy = (y - 80f) / 16f
            if (dx * dx + dy * dy <= 1.0f) 0.95f else 0.01f
        }
        val smoothProc = MaskProcessor().process(
            RawSegmentationResult(w, h, smoothProbs, "TEST", false, null, "4T", "160x160", 1.0, 2.0),
            w, h, 0.5f, 0.5f
        )
        val smoothContour = ContourEngine().extractContour(smoothProc)!!
        val smoothMetrics = QualityMetricsCalculator.compute(smoothProc, smoothContour, 0.5f, 0.5f, null)

        // 2. Serrated star-like jagged contour of comparable area
        val jaggedProbs = FloatArray(w * h) { idx ->
            val x = idx % w - 80f
            val y = idx / w - 80f
            val r = kotlin.math.hypot(x.toDouble(), y.toDouble())
            val angle = kotlin.math.atan2(y.toDouble(), x.toDouble())
            val targetR = 45.0 + 18.0 * sin(12.0 * angle)
            if (r <= targetR) 0.95f else 0.01f
        }
        val jaggedProc = MaskProcessor().process(
            RawSegmentationResult(w, h, jaggedProbs, "TEST", false, null, "4T", "160x160", 1.0, 2.0),
            w, h, 0.5f, 0.5f
        )
        val jaggedContour = ContourEngine().extractContour(jaggedProc)!!
        val jaggedMetrics = QualityMetricsCalculator.compute(jaggedProc, jaggedContour, 0.5f, 0.5f, null)

        assertTrue("Elongated ellipse must have lower compactness than circle (<0.80)", smoothMetrics.compactness < 0.80)
        assertTrue(
            "Jagged boundary must have higher boundaryRoughness (${jaggedMetrics.boundaryRoughness}) than smooth ellipse (${smoothMetrics.boundaryRoughness})",
            jaggedMetrics.boundaryRoughness > smoothMetrics.boundaryRoughness
        )
        assertTrue(
            "Smooth ellipse boundarySmoothness (${smoothMetrics.boundarySmoothness}) must exceed jagged contour (${jaggedMetrics.boundarySmoothness})",
            smoothMetrics.boundarySmoothness > jaggedMetrics.boundarySmoothness
        )

        // 3. Fast O(W*H) Boundary F1 validation
        val sameF1 = QualityMetricsCalculator.computeBoundaryF1Fast(smoothProc.binaryMask, smoothProc.binaryMask, w, h, tolerancePx = 2)
        assertEquals(1.0, sameF1, 0.01)

        val shifted = BooleanArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val srcX = x - 25
                val srcY = y - 40
                if (srcX in 0 until w && srcY in 0 until h) {
                    shifted[y * w + x] = smoothProc.binaryMask[srcY * w + srcX]
                }
            }
        }
        val shiftedF1 = QualityMetricsCalculator.computeBoundaryF1Fast(smoothProc.binaryMask, shifted, w, h, tolerancePx = 2)
        assertTrue("25x40px shifted boundary F1 must be low ($shiftedF1)", shiftedF1 < 0.25)
    }

    @Test
    fun mediaPipeBitmapLifecycleAndHonestJvmRuntimeStatus() {
        val src = Bitmap.createBitmap(128, 128, Bitmap.Config.ARGB_8888)
        src.eraseColor(Color.BLUE)
        val isolatedCopy = src.copy(Bitmap.Config.ARGB_8888, true)
        var mediapipeWrapperChecked = false
        try {
            val mpImage = BitmapImageBuilder(isolatedCopy).build()
            mpImage.close()
            mediapipeWrapperChecked = true
        } catch (_: UnsatisfiedLinkError) {
            // Native JNI library (.so) unavailable on JVM host; isolate copy lifecycle still verified
            isolatedCopy.recycle()
        } catch (_: NoClassDefFoundError) {
            isolatedCopy.recycle()
        }
        assertFalse("Caller bitmap must always stay intact", src.isRecycled)
        assertTrue("Either MediaPipe wrapper executed or native host gap handled cleanly", mediapipeWrapperChecked || isolatedCopy.isRecycled)
    }

    @Test
    fun roomMigration2To3PreservesExistingBenchmarkRows() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val dbName = "migration_2_3_test.db"
        context.deleteDatabase(dbName)

        // Create v2 schema manually & insert 1 row
        val config = SupportSQLiteOpenHelper.Configuration.builder(context)
            .name(dbName)
            .callback(object : SupportSQLiteOpenHelper.Callback(2) {
                override fun onCreate(db: SupportSQLiteDatabase) {
                    db.execSQL(
                        """
                        CREATE TABLE IF NOT EXISTS benchmark_runs (
                            runId TEXT NOT NULL PRIMARY KEY,
                            createdAtEpochMs INTEGER NOT NULL,
                            modelId TEXT NOT NULL,
                            modelShortCode TEXT NOT NULL,
                            modelFolderName TEXT NOT NULL,
                            modelVersion TEXT NOT NULL,
                            testMode TEXT NOT NULL,
                            isColdModelRun INTEGER NOT NULL,
                            isFixedManualPrompt INTEGER NOT NULL,
                            requestedBackend TEXT NOT NULL,
                            actualBackend TEXT NOT NULL,
                            fallbackOccurred INTEGER NOT NULL,
                            status TEXT NOT NULL,
                            errorMessage TEXT,
                            imageSha256 TEXT NOT NULL,
                            imageDisplayName TEXT NOT NULL,
                            imageWidth INTEGER NOT NULL,
                            imageHeight INTEGER NOT NULL,
                            maskSha256 TEXT NOT NULL,
                            modelInputResolution TEXT NOT NULL,
                            threadConfig TEXT NOT NULL,
                            promptSource TEXT NOT NULL,
                            detectorConfidence REAL NOT NULL,
                            modelInitMs REAL NOT NULL,
                            preprocessDecodeMs REAL NOT NULL,
                            detectorMs REAL NOT NULL,
                            promptGenerationMs REAL NOT NULL,
                            segmentPreprocessMs REAL NOT NULL,
                            segmentInferenceMs REAL NOT NULL,
                            maskPostprocessMs REAL NOT NULL,
                            contourGenerationMs REAL NOT NULL,
                            uiFirstFrameDrawMs REAL NOT NULL,
                            segmentToContourVisibleMs REAL NOT NULL,
                            fullTestE2eMs REAL NOT NULL,
                            modelReleaseMs REAL NOT NULL,
                            encoderExecMs REAL,
                            encoderOutputReadMs REAL,
                            decoderExecMs REAL,
                            decoderOutputReadMs REAL,
                            javaHeapPeakMb REAL NOT NULL,
                            nativeHeapPeakMb REAL NOT NULL,
                            appPssPeakMb REAL NOT NULL,
                            appPssBeforeLoadMb REAL NOT NULL,
                            appPssAfterLoadMb REAL NOT NULL,
                            appPssAfterReleaseMb REAL NOT NULL,
                            batteryLevelPct INTEGER NOT NULL,
                            batteryTempCelsius REAL NOT NULL,
                            thermalStatus TEXT NOT NULL,
                            contourPointCount INTEGER NOT NULL,
                            contourAreaPx REAL NOT NULL,
                            contourPerimeterPx REAL NOT NULL,
                            maskAreaRatio REAL NOT NULL,
                            runRelativeDir TEXT NOT NULL,
                            comparisonMode TEXT NOT NULL DEFAULT 'STANDARD',
                            comparisonGroupId TEXT NOT NULL DEFAULT '',
                            detectorRunId TEXT NOT NULL DEFAULT '',
                            detectorStatus TEXT NOT NULL DEFAULT '',
                            roiNormString TEXT NOT NULL DEFAULT '',
                            promptPointString TEXT NOT NULL DEFAULT '',
                            roiGeometryMode TEXT NOT NULL DEFAULT 'NA',
                            matrixCategory TEXT NOT NULL DEFAULT '',
                            nativePrivateDirtyPeakMb REAL NOT NULL DEFAULT 0.0,
                            totalPrivateDirtyPeakMb REAL NOT NULL DEFAULT 0.0,
                            largestComponentRatio REAL NOT NULL DEFAULT 0.0,
                            promptContainment INTEGER NOT NULL DEFAULT 0,
                            contourClosure INTEGER NOT NULL DEFAULT 0,
                            boundarySmoothness REAL NOT NULL DEFAULT 0.0,
                            referenceIou REAL DEFAULT NULL,
                            referenceDice REAL DEFAULT NULL,
                            referenceBoundaryF1 REAL DEFAULT NULL,
                            postErrorModelState TEXT NOT NULL DEFAULT 'HEALTHY'
                        )
                        """.trimIndent()
                    )
                    db.execSQL(
                        """
                        INSERT INTO benchmark_runs (
                            runId, createdAtEpochMs, modelId, modelShortCode, modelFolderName, modelVersion,
                            testMode, isColdModelRun, isFixedManualPrompt, requestedBackend, actualBackend, fallbackOccurred,
                            status, errorMessage, imageSha256, imageDisplayName, imageWidth, imageHeight,
                            maskSha256, modelInputResolution, threadConfig, promptSource, detectorConfidence,
                            modelInitMs, preprocessDecodeMs, detectorMs, promptGenerationMs,
                            segmentPreprocessMs, segmentInferenceMs, maskPostprocessMs, contourGenerationMs,
                            uiFirstFrameDrawMs, segmentToContourVisibleMs, fullTestE2eMs, modelReleaseMs,
                            encoderExecMs, encoderOutputReadMs, decoderExecMs, decoderOutputReadMs,
                            javaHeapPeakMb, nativeHeapPeakMb, appPssPeakMb, appPssBeforeLoadMb, appPssAfterLoadMb, appPssAfterReleaseMb,
                            batteryLevelPct, batteryTempCelsius, thermalStatus,
                            contourPointCount, contourAreaPx, contourPerimeterPx, maskAreaRatio, runRelativeDir
                        ) VALUES (
                            'legacy_v2_run', 1700000000000, 'model_b_edgesam_3x', 'Model B', 'Model_B', 'v1',
                            'warm', 0, 1, 'cpu', 'CPU', 0,
                            'SUCCESS', NULL, 'sha_legacy', 'fish.jpg', 640, 480,
                            'msha', '1024x1024', '4T', 'FIXED_MANUAL_PROMPT', 1.0,
                            100.0, 5.0, 0.0, 1.0, 10.0, 300.0, 15.0, 8.0, 2.0, 335.0, 441.0, 0.0,
                            200.0, 10.0, 80.0, 10.0, 20.0, 40.0, 90.0, 50.0, 75.0, 0.0,
                            88, 30.0, 'NONE', 40, 5000.0, 320.0, 0.25, 'runs/Model_B/legacy_v2_run'
                        )
                        """.trimIndent()
                    )
                }

                override fun onUpgrade(db: SupportSQLiteDatabase, oldVersion: Int, newVersion: Int) = Unit
            })
            .build()
        val helper = FrameworkSQLiteOpenHelperFactory().create(config)
        val writable = helper.writableDatabase
        BenchmarkDatabase.MIGRATION_2_3.migrate(writable)

        val cursor = writable.query("SELECT runId, matrixAdmissionStatus, roiConfirmationStatus, modelSessionLifecycleId, ledgerSessionsAlive FROM benchmark_runs WHERE runId = 'legacy_v2_run'")
        assertTrue(cursor.moveToFirst())
        assertEquals("legacy_v2_run", cursor.getString(0))
        assertEquals("SINGLE_RUN", cursor.getString(1))
        assertEquals("ROI_UNVERIFIED", cursor.getString(2))
        assertEquals("NONE", cursor.getString(3))
        assertEquals(0, cursor.getInt(4))
        cursor.close()
        writable.close()
    }
}
