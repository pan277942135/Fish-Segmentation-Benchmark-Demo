package com.example.benchmark.core

import android.graphics.Bitmap
import android.os.SystemClock
import com.example.mask.ProcessedMaskOutcome
import java.util.Collections
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

class BitmapLifecycleTracker(
    private val runId: String,
    private val modelId: String,
    private val originNs: Long = SystemClock.elapsedRealtimeNanos()
) {
    private val events = Collections.synchronizedList(mutableListOf<BitmapLifecycleEvent>())

    fun record(
        stage: String,
        owner: String,
        bitmap: Bitmap?,
        recycledBefore: Boolean,
        action: String,
        note: String = ""
    ) {
        val offsetMs = ((SystemClock.elapsedRealtimeNanos() - originNs).coerceAtLeast(0L)) / 1_000_000L
        val w = try { bitmap?.width ?: 0 } catch (_: Throwable) { 0 }
        val h = try { bitmap?.height ?: 0 } catch (_: Throwable) { 0 }
        val cfg = try { bitmap?.config?.name ?: "NULL" } catch (_: Throwable) { "UNKNOWN" }
        val recycledAfter = try { bitmap?.isRecycled ?: true } catch (_: Throwable) { true }
        events.add(
            BitmapLifecycleEvent(
                runId = runId,
                modelId = modelId,
                stage = stage,
                owner = owner,
                width = w,
                height = h,
                config = cfg,
                recycledBefore = recycledBefore,
                recycledAfter = recycledAfter,
                action = action,
                note = note,
                timestampOffsetMs = offsetMs
            )
        )
    }

    fun snapshot(): List<BitmapLifecycleEvent> = synchronized(events) { events.toList() }
}

/**
 * Cross-run authoritative ledger tracking lifecycle of every SessionOptions, Session, Tensor, Result, and Bitmap
 * across all runs and MEMORY_STABILITY sessions.
 */
class NativeResourceLedger {
    private val entries = ConcurrentHashMap<String, NativeResourceLedgerEvent>()
    private val seq = AtomicInteger(0)
    private val lifecycleSeq = AtomicInteger(0)
    private val activeLifecycleIdByModel = ConcurrentHashMap<CandidateModel, String>()
    private val openSessionIdsByModel = ConcurrentHashMap<CandidateModel, MutableList<String>>()

    val sessionsCreatedTotal = AtomicInteger(0)
    val sessionsClosedTotal = AtomicInteger(0)
    val sessionOptionsCreatedTotal = AtomicInteger(0)
    val sessionOptionsClosedTotal = AtomicInteger(0)
    val tensorsCreatedTotal = AtomicInteger(0)
    val tensorsClosedTotal = AtomicInteger(0)
    val resultsCreatedTotal = AtomicInteger(0)
    val resultsClosedTotal = AtomicInteger(0)
    val bitmapsCreatedTotal = AtomicInteger(0)
    val bitmapsRecycledTotal = AtomicInteger(0)

    fun getOrCreateSessionLifecycleId(model: CandidateModel): String {
        return activeLifecycleIdByModel.computeIfAbsent(model) {
            "sess_${model.folderName}_${lifecycleSeq.incrementAndGet()}"
        }
    }

    fun activeSessionLifecycleId(model: CandidateModel): String {
        return activeLifecycleIdByModel[model] ?: "NONE"
    }

    fun recordCreated(
        resourceType: String,
        model: CandidateModel,
        lifecycleId: String,
        runId: String,
        stabilitySessionId: String = "",
        note: String = ""
    ): String {
        val resId = "${resourceType.lowercase()}_${seq.incrementAndGet()}"
        val ev = NativeResourceLedgerEvent(
            resourceId = resId,
            resourceType = resourceType,
            modelId = model.id,
            modelSessionLifecycleId = lifecycleId,
            createdRunId = runId,
            releasedRunId = null,
            currentState = "ALIVE",
            timestampMs = System.currentTimeMillis(),
            stabilitySessionId = stabilitySessionId,
            note = note
        )
        entries[resId] = ev
        when (resourceType) {
            "SESSION_OPTIONS" -> sessionOptionsCreatedTotal.incrementAndGet()
            "SESSION" -> {
                sessionsCreatedTotal.incrementAndGet()
                val list = openSessionIdsByModel.computeIfAbsent(model) { Collections.synchronizedList(mutableListOf()) }
                list.add(resId)
            }
            "TENSOR" -> tensorsCreatedTotal.incrementAndGet()
            "RESULT" -> resultsCreatedTotal.incrementAndGet()
            "BITMAP" -> bitmapsCreatedTotal.incrementAndGet()
        }
        return resId
    }

    fun recordReleased(
        resourceId: String?,
        resourceType: String,
        releasedRunId: String,
        newState: String = "CLOSED",
        note: String = ""
    ) {
        if (resourceId == null) return
        val prev = entries[resourceId] ?: return
        if (prev.currentState != "ALIVE") return
        entries[resIdFix(resourceId)] = prev.copy(
            releasedRunId = releasedRunId,
            currentState = newState,
            note = if (note.isNotBlank()) note else prev.note
        )
        when (resourceType) {
            "SESSION_OPTIONS" -> sessionOptionsClosedTotal.incrementAndGet()
            "SESSION" -> sessionsClosedTotal.incrementAndGet()
            "TENSOR" -> tensorsClosedTotal.incrementAndGet()
            "RESULT" -> resultsClosedTotal.incrementAndGet()
            "BITMAP" -> bitmapsRecycledTotal.incrementAndGet()
        }
    }

    private fun resIdFix(id: String): String = id

    fun closeAllSessionsForModel(model: CandidateModel, releasedRunId: String, note: String = "Session released") {
        val list = openSessionIdsByModel.remove(model)
        if (list != null) {
            synchronized(list) {
                list.forEach { resId ->
                    recordReleased(resId, "SESSION", releasedRunId, "CLOSED", note)
                }
            }
        }
        activeLifecycleIdByModel.remove(model)
    }

    fun sessionsAlive(): Int = (sessionsCreatedTotal.get() - sessionsClosedTotal.get()).coerceAtLeast(0)
    fun tensorsAlive(): Int = (tensorsCreatedTotal.get() - tensorsClosedTotal.get()).coerceAtLeast(0)
    fun resultsAlive(): Int = (resultsCreatedTotal.get() - resultsClosedTotal.get()).coerceAtLeast(0)
    fun sessionOptionsAlive(): Int = (sessionOptionsCreatedTotal.get() - sessionOptionsClosedTotal.get()).coerceAtLeast(0)
    fun bitmapsAlive(): Int = (bitmapsCreatedTotal.get() - bitmapsRecycledTotal.get()).coerceAtLeast(0)

    fun snapshotEvents(): List<NativeResourceLedgerEvent> =
        entries.values.sortedBy { it.timestampMs }

    fun reset() {
        entries.clear()
        activeLifecycleIdByModel.clear()
        openSessionIdsByModel.clear()
        sessionsCreatedTotal.set(0)
        sessionsClosedTotal.set(0)
        sessionOptionsCreatedTotal.set(0)
        sessionOptionsClosedTotal.set(0)
        tensorsCreatedTotal.set(0)
        tensorsClosedTotal.set(0)
        resultsCreatedTotal.set(0)
        resultsClosedTotal.set(0)
        bitmapsCreatedTotal.set(0)
        bitmapsRecycledTotal.set(0)
    }
}

class NativeResourceCounter(
    private val ledger: NativeResourceLedger = NativeResourceLedger(),
    private val model: CandidateModel = CandidateModel.MODEL_A_MAGICTOUCH,
    val runId: String = "standalone",
    val stabilitySessionId: String = ""
) {
    val sessionOptionsCreated = AtomicInteger(0)
    val sessionOptionsClosed = AtomicInteger(0)
    val sessionsCreated = AtomicInteger(0)
    val sessionsClosed = AtomicInteger(0)
    val inputTensorsCreated = AtomicInteger(0)
    val inputTensorsClosed = AtomicInteger(0)
    val resultObjectsCreated = AtomicInteger(0)
    val resultObjectsClosed = AtomicInteger(0)
    val tempBitmapsCreated = AtomicInteger(0)
    val tempBitmapsRecycled = AtomicInteger(0)
    val doubleRecyclePrevented = AtomicInteger(0)
    val releaseCalled = AtomicBoolean(false)
    val releaseSuccess = AtomicBoolean(false)

    private val openOptionIds = Collections.synchronizedList(mutableListOf<String>())
    private val openTensorIds = Collections.synchronizedList(mutableListOf<String>())
    private val openResultIds = Collections.synchronizedList(mutableListOf<String>())
    private val openBitmapIds = Collections.synchronizedMap(java.util.IdentityHashMap<Bitmap, String>())

    fun lifecycleId(): String = ledger.getOrCreateSessionLifecycleId(model)

    fun currentOrNoneLifecycleId(): String = ledger.activeSessionLifecycleId(model)

    fun onSessionOptionsCreated(note: String = ""): String {
        sessionOptionsCreated.incrementAndGet()
        val id = ledger.recordCreated("SESSION_OPTIONS", model, lifecycleId(), runId, stabilitySessionId, note)
        openOptionIds.add(id)
        return id
    }

    fun onSessionOptionsClosed(id: String? = null) {
        sessionOptionsClosed.incrementAndGet()
        val target = id ?: synchronized(openOptionIds) { openOptionIds.removeLastOrNull() }
        ledger.recordReleased(target, "SESSION_OPTIONS", runId, "CLOSED")
    }

    fun onSessionCreated(note: String = ""): String {
        sessionsCreated.incrementAndGet()
        return ledger.recordCreated("SESSION", model, lifecycleId(), runId, stabilitySessionId, note)
    }

    fun onSessionReleased(note: String = "") {
        sessionsClosed.incrementAndGet()
        ledger.closeAllSessionsForModel(model, runId, note)
    }

    fun onAllModelSessionsClosed(closedCount: Int, note: String = "") {
        sessionsClosed.addAndGet(closedCount)
        ledger.closeAllSessionsForModel(model, runId, note)
    }

    fun onTensorCreated(note: String = ""): String {
        inputTensorsCreated.incrementAndGet()
        val id = ledger.recordCreated("TENSOR", model, currentOrNoneLifecycleId(), runId, stabilitySessionId, note)
        openTensorIds.add(id)
        return id
    }

    fun onTensorClosed(id: String? = null) {
        inputTensorsClosed.incrementAndGet()
        val target = id ?: synchronized(openTensorIds) { openTensorIds.removeLastOrNull() }
        ledger.recordReleased(target, "TENSOR", runId, "CLOSED")
    }

    fun onResultCreated(note: String = ""): String {
        resultObjectsCreated.incrementAndGet()
        val id = ledger.recordCreated("RESULT", model, currentOrNoneLifecycleId(), runId, stabilitySessionId, note)
        openResultIds.add(id)
        return id
    }

    fun onResultClosed(id: String? = null) {
        resultObjectsClosed.incrementAndGet()
        val target = id ?: synchronized(openResultIds) { openResultIds.removeLastOrNull() }
        ledger.recordReleased(target, "RESULT", runId, "CLOSED")
    }

    fun onTempBitmapCreated(bmp: Bitmap?, note: String = "") {
        if (bmp == null) return
        tempBitmapsCreated.incrementAndGet()
        val id = ledger.recordCreated("BITMAP", model, currentOrNoneLifecycleId(), runId, stabilitySessionId, note)
        synchronized(openBitmapIds) {
            openBitmapIds[bmp] = id
        }
    }

    fun onTempBitmapRecycledExternally(bmp: Bitmap?, state: String = "RECYCLED", note: String = "") {
        if (bmp == null) return
        tempBitmapsRecycled.incrementAndGet()
        val id = synchronized(openBitmapIds) { openBitmapIds.remove(bmp) }
        ledger.recordReleased(id, "BITMAP", runId, state, note)
    }

    fun safeRecycleTempBitmap(
        bmp: Bitmap?,
        callerOwned: Bitmap?,
        tracker: BitmapLifecycleTracker?,
        stage: String,
        owner: String
    ) {
        if (bmp == null) return
        if (callerOwned != null && bmp === callerOwned) {
            tracker?.record(
                stage = stage,
                owner = owner,
                bitmap = bmp,
                recycledBefore = bmp.isRecycled,
                action = "SKIP_RECYCLE_SHARED_CALLER_BITMAP",
                note = "createScaledBitmap returned caller instance; ownership preserved"
            )
            return
        }
        val before = bmp.isRecycled
        if (before) {
            doubleRecyclePrevented.incrementAndGet()
            val id = synchronized(openBitmapIds) { openBitmapIds.remove(bmp) }
            ledger.recordReleased(id, "BITMAP", runId, "DOUBLE_RECYCLE_PREVENTED", "already recycled")
            tracker?.record(
                stage = stage,
                owner = owner,
                bitmap = bmp,
                recycledBefore = true,
                action = "PREVENT_DOUBLE_RECYCLE",
                note = "already recycled"
            )
            return
        }
        bmp.recycle()
        tempBitmapsRecycled.incrementAndGet()
        val id = synchronized(openBitmapIds) { openBitmapIds.remove(bmp) }
        ledger.recordReleased(id, "BITMAP", runId, "RECYCLED", "recycled cleanly")
        tracker?.record(
            stage = stage,
            owner = owner,
            bitmap = bmp,
            recycledBefore = false,
            action = "RECYCLE_OWNED_TEMP_BITMAP",
            note = "recycled cleanly"
        )
    }

    fun buildAudit(
        runId: String,
        modelId: String,
        backend: String,
        callerBitmapIntact: Boolean,
        sessionNullAfterRelease: Boolean,
        postErrorHealth: String,
        notes: String
    ): NativeResourceAudit {
        return NativeResourceAudit(
            runId = runId,
            modelId = modelId,
            backend = backend,
            modelSessionLifecycleId = currentOrNoneLifecycleId(),
            stabilitySessionId = stabilitySessionId,
            sessionOptionsCreated = sessionOptionsCreated.get(),
            sessionOptionsClosed = sessionOptionsClosed.get(),
            sessionsCreated = sessionsCreated.get(),
            sessionsClosed = sessionsClosed.get(),
            inputTensorsCreated = inputTensorsCreated.get(),
            inputTensorsClosed = inputTensorsClosed.get(),
            resultObjectsCreated = resultObjectsCreated.get(),
            resultObjectsClosed = resultObjectsClosed.get(),
            tempBitmapsCreated = tempBitmapsCreated.get(),
            tempBitmapsRecycled = tempBitmapsRecycled.get(),
            doubleRecyclePrevented = doubleRecyclePrevented.get(),
            callerBitmapIntact = callerBitmapIntact,
            releaseCalled = releaseCalled.get(),
            releaseSuccess = releaseSuccess.get(),
            sessionNullAfterRelease = sessionNullAfterRelease,
            ledgerSessionsCreatedTotal = ledger.sessionsCreatedTotal.get(),
            ledgerSessionsClosedTotal = ledger.sessionsClosedTotal.get(),
            ledgerSessionsAlive = ledger.sessionsAlive(),
            ledgerTensorsAlive = ledger.tensorsAlive(),
            ledgerResultsAlive = ledger.resultsAlive(),
            postErrorHealth = postErrorHealth,
            notes = notes
        )
    }
}

object MatrixAdmissionEvaluator {

    fun evaluate(slots: List<MatrixSlotItem>): MatrixReadinessReport {
        val total = slots.size
        val assigned = slots.filter { it.image != null }
        val assignedCount = assigned.size
        if (assignedCount == 0) {
            return MatrixReadinessReport(
                admissionStatus = MatrixAdmissionStatus.EMPTY_FORBIDDEN,
                assignedSlots = 0,
                totalSlots = total,
                uniqueShaCount = 0,
                duplicateShas = emptyList(),
                customGalleryCount = 0,
                bundledSampleCount = 0,
                allCategoriesCovered = false,
                verifiedRoiCount = 0,
                unverifiedRoiCount = 0,
                fullMatrixPassEligible = false,
                verdictTag = "BLOCKED",
                blockingReason = "测试矩阵无已指派图片 (0/$total)，禁止启动"
            )
        }

        val shaGroups = assigned.groupBy { it.image!!.sha256 }
        val duplicateShas = shaGroups.filterValues { it.size > 1 }.keys.toList()
        val uniqueShaCount = shaGroups.size
        val customCount = assigned.count { it.imageSourceType == "CUSTOM_GALLERY" }
        val bundledCount = assigned.count { it.imageSourceType == "BUNDLED_SAMPLE" }
        val allCatsCovered = TestImageCategory.entries.all { cat -> assigned.any { it.category == cat } }
        val verifiedRoiCount = assigned.count { it.roiVerifiedByUser }
        val unverifiedRoiCount = assignedCount - verifiedRoiCount

        if (duplicateShas.isNotEmpty()) {
            return MatrixReadinessReport(
                admissionStatus = MatrixAdmissionStatus.DUPLICATE_SHA_FORBIDDEN,
                assignedSlots = assignedCount,
                totalSlots = total,
                uniqueShaCount = uniqueShaCount,
                duplicateShas = duplicateShas,
                customGalleryCount = customCount,
                bundledSampleCount = bundledCount,
                allCategoriesCovered = allCatsCovered,
                verifiedRoiCount = verifiedRoiCount,
                unverifiedRoiCount = unverifiedRoiCount,
                fullMatrixPassEligible = false,
                verdictTag = "BLOCKED",
                blockingReason = "检测到重复图片 SHA-256 (${duplicateShas.joinToString { it.take(8) }})，禁止同一图片冒充不同测试样本"
            )
        }

        val isFullSlots = assignedCount == total && total >= 10 && uniqueShaCount == total && allCatsCovered
        val status = if (isFullSlots) MatrixAdmissionStatus.FULL_MATRIX else MatrixAdmissionStatus.PARTIAL_MATRIX
        val fullPassEligible = isFullSlots && customCount == total && unverifiedRoiCount == 0
        val verdictTag = if (fullPassEligible) "FULL_MATRIX_PASS_ELIGIBLE" else "PARTIAL_MATRIX"

        return MatrixReadinessReport(
            admissionStatus = status,
            assignedSlots = assignedCount,
            totalSlots = total,
            uniqueShaCount = uniqueShaCount,
            duplicateShas = emptyList(),
            customGalleryCount = customCount,
            bundledSampleCount = bundledCount,
            allCategoriesCovered = allCatsCovered,
            verifiedRoiCount = verifiedRoiCount,
            unverifiedRoiCount = unverifiedRoiCount,
            fullMatrixPassEligible = fullPassEligible,
            verdictTag = verdictTag,
            blockingReason = null
        )
    }
}

data class BoundaryQualityBreakdown(
    val boundaryRoughness: Double,
    val curvatureVariation: Double,
    val compactness: Double,
    val boundarySmoothness: Double
)

object QualityMetricsCalculator {

    fun compute(
        maskOutcome: ProcessedMaskOutcome,
        contour: ContourResult?,
        promptXNorm: Float,
        promptYNorm: Float,
        referenceMask: ReferenceMaskInput? = null
    ): SegmentationQualityMetrics {
        val w = maskOutcome.width
        val h = maskOutcome.height
        val mask = maskOutcome.binaryMask

        val px = (promptXNorm * w).toInt().coerceIn(0, (w - 1).coerceAtLeast(0))
        val py = (promptYNorm * h).toInt().coerceIn(0, (h - 1).coerceAtLeast(0))
        val promptInside = w > 0 && h > 0 && mask[py * w + px]

        val promptDistPx = if (promptInside) 0.0 else nearestForegroundDistancePx(mask, w, h, px, py)

        val breakdown = contour?.let { computeBoundaryBreakdown(it) }
            ?: BoundaryQualityBreakdown(0.0, 0.0, 0.0, 0.0)
        val closure = contour != null && contour.boundaryClosed && contour.areaPx > 0.0 && contour.pointsPixel.size >= 4

        var refIou: Double? = null
        var refDice: Double? = null
        var refBoundaryF1: Double? = null

        if (referenceMask != null && referenceMask.width == w && referenceMask.height == h && referenceMask.binaryMask.size == mask.size) {
            val ref = referenceMask.binaryMask
            var inter = 0L
            var union = 0L
            var predCount = 0L
            var refCount = 0L
            for (i in mask.indices) {
                val p = mask[i]
                val g = ref[i]
                if (p) predCount++
                if (g) refCount++
                if (p && g) inter++
                if (p || g) union++
            }
            refIou = if (union > 0) inter.toDouble() / union.toDouble() else 0.0
            refDice = if (predCount + refCount > 0) (2.0 * inter.toDouble()) / (predCount + refCount).toDouble() else 0.0
            refBoundaryF1 = computeBoundaryF1Fast(mask, ref, w, h, tolerancePx = 2)
        }

        return SegmentationQualityMetrics(
            maskAreaRatio = maskOutcome.maskAreaRatio,
            largestComponentRatio = maskOutcome.largestComponentRatio,
            promptContainment = promptInside,
            promptDistancePx = promptDistPx,
            contourClosure = closure,
            boundaryRoughness = breakdown.boundaryRoughness,
            curvatureVariation = breakdown.curvatureVariation,
            compactness = breakdown.compactness,
            boundarySmoothness = breakdown.boundarySmoothness,
            referenceIou = refIou,
            referenceDice = refDice,
            referenceBoundaryF1 = refBoundaryF1
        )
    }

    /**
     * Separates shape compactness cleanly from local boundary roughness & curvature variation.
     */
    fun computeBoundaryBreakdown(contour: ContourResult): BoundaryQualityBreakdown {
        val pts = contour.pointsPixel
        if (pts.size < 4 || contour.perimeterPx <= 1e-6 || contour.areaPx <= 1e-6) {
            return BoundaryQualityBreakdown(0.0, 0.0, 0.0, 0.0)
        }

        // 1. Compactness (pure shape metric: isoperimetric quotient 4*PI*A / P^2)
        val compactness = ((4.0 * PI * contour.areaPx) / (contour.perimeterPx * contour.perimeterPx)).coerceIn(0.0, 1.0)

        // 2. Boundary Roughness: relative perimeter excess against 2-pass midpoint-smoothed polygon
        var smoothedPts = pts
        repeat(2) {
            val next = ArrayList<ContourPoint>(smoothedPts.size)
            for (i in smoothedPts.indices) {
                val prev = smoothedPts[(i - 1 + smoothedPts.size) % smoothedPts.size]
                val curr = smoothedPts[i]
                val nxt = smoothedPts[(i + 1) % smoothedPts.size]
                next.add(
                    ContourPoint(
                        x = 0.25f * prev.x + 0.50f * curr.x + 0.25f * nxt.x,
                        y = 0.25f * prev.y + 0.50f * curr.y + 0.25f * nxt.y
                    )
                )
            }
            smoothedPts = next
        }
        var smoothPerim = 0.0
        for (i in smoothedPts.indices) {
            val a = smoothedPts[i]
            val b = smoothedPts[(i + 1) % smoothedPts.size]
            smoothPerim += hypot((b.x - a.x).toDouble(), (b.y - a.y).toDouble())
        }
        val boundaryRoughness = ((contour.perimeterPx - smoothPerim) / contour.perimeterPx).coerceIn(0.0, 1.0)

        // 3. Curvature Variation: normalized std-dev + mean absolute turning change across contour vertices
        val turns = DoubleArray(pts.size)
        var turnCount = 0
        var sum = 0.0
        for (i in pts.indices) {
            val prev = pts[(i - 1 + pts.size) % pts.size]
            val curr = pts[i]
            val next = pts[(i + 1) % pts.size]
            val v1x = (curr.x - prev.x).toDouble()
            val v1y = (curr.y - prev.y).toDouble()
            val v2x = (next.x - curr.x).toDouble()
            val v2y = (next.y - curr.y).toDouble()
            val len1 = hypot(v1x, v1y)
            val len2 = hypot(v2x, v2y)
            if (len1 > 1e-3 && len2 > 1e-3) {
                val cosTheta = ((v1x * v2x + v1y * v2y) / (len1 * len2)).coerceIn(-1.0, 1.0)
                val turn = acos(cosTheta)
                turns[turnCount++] = turn
                sum += turn
            }
        }
        val curvatureVariation = if (turnCount > 1) {
            val mean = sum / turnCount
            var sqSum = 0.0
            for (k in 0 until turnCount) {
                val d = turns[k] - mean
                sqSum += d * d
            }
            val stdRad = kotlin.math.sqrt(sqSum / turnCount)
            (stdRad / (PI * 0.5)).coerceIn(0.0, 1.0)
        } else 0.0

        // Derived pure boundary smoothness (independent of shape compactness!)
        val pureSmoothness = (1.0 - (0.55 * boundaryRoughness + 0.45 * curvatureVariation)).coerceIn(0.0, 1.0)
        return BoundaryQualityBreakdown(
            boundaryRoughness = boundaryRoughness,
            curvatureVariation = curvatureVariation,
            compactness = compactness,
            boundarySmoothness = pureSmoothness
        )
    }

    /**
     * O(W * H) linear-time Boundary F1 using 2-pass Chamfer (3-4) distance transform instead of O(N^2) loops.
     */
    fun computeBoundaryF1Fast(
        pred: BooleanArray,
        gt: BooleanArray,
        w: Int,
        h: Int,
        tolerancePx: Int = 2
    ): Double {
        if (w <= 0 || h <= 0) return 0.0
        val step = max(1, max(w, h) / 384)
        val gw = (w + step - 1) / step
        val gh = (h + step - 1) / step

        val predEdge = BooleanArray(gw * gh)
        val gtEdge = BooleanArray(gw * gh)
        var predEdgeCount = 0
        var gtEdgeCount = 0

        for (gy in 0 until gh) {
            val y = min(h - 1, gy * step)
            for (gx in 0 until gw) {
                val x = min(w - 1, gx * step)
                val idx = y * w + x
                val gIdx = gy * gw + gx
                if (pred[idx] && isBoundaryPixel(pred, w, h, x, y, step)) {
                    predEdge[gIdx] = true
                    predEdgeCount++
                }
                if (gt[idx] && isBoundaryPixel(gt, w, h, x, y, step)) {
                    gtEdge[gIdx] = true
                    gtEdgeCount++
                }
            }
        }

        if (predEdgeCount == 0 || gtEdgeCount == 0) return 0.0

        val scaledTol = max(1, (tolerancePx + step - 1) / step) * 3 // 3 units per cardinal pixel step
        val distToGt = chamferDistance34(gtEdge, gw, gh)
        val distToPred = chamferDistance34(predEdge, gw, gh)

        var predHits = 0
        var gtHits = 0
        for (i in 0 until gw * gh) {
            if (predEdge[i] && distToGt[i] <= scaledTol) predHits++
            if (gtEdge[i] && distToPred[i] <= scaledTol) gtHits++
        }
        val prec = predHits.toDouble() / predEdgeCount.toDouble()
        val rec = gtHits.toDouble() / gtEdgeCount.toDouble()
        return if (prec + rec > 0.0) (2.0 * prec * rec) / (prec + rec) else 0.0
    }

    private fun isBoundaryPixel(mask: BooleanArray, w: Int, h: Int, x: Int, y: Int, step: Int): Boolean {
        if (x < step || y < step || x >= w - step || y >= h - step) return true
        val idx = y * w + x
        return !mask[idx - step] || !mask[idx + step] || !mask[idx - step * w] || !mask[idx + step * w]
    }

    private fun chamferDistance34(edge: BooleanArray, w: Int, h: Int): IntArray {
        val inf = (w + h) * 10
        val dist = IntArray(w * h) { i -> if (edge[i]) 0 else inf }
        // Forward pass
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                val i = row + x
                var d = dist[i]
                if (d == 0) continue
                if (x > 0) d = min(d, dist[i - 1] + 3)
                if (y > 0) {
                    d = min(d, dist[i - w] + 3)
                    if (x > 0) d = min(d, dist[i - w - 1] + 4)
                    if (x + 1 < w) d = min(d, dist[i - w + 1] + 4)
                }
                dist[i] = d
            }
        }
        // Backward pass
        for (y in h - 1 downTo 0) {
            val row = y * w
            for (x in w - 1 downTo 0) {
                val i = row + x
                var d = dist[i]
                if (d == 0) continue
                if (x + 1 < w) d = min(d, dist[i + 1] + 3)
                if (y + 1 < h) {
                    d = min(d, dist[i + w] + 3)
                    if (x > 0) d = min(d, dist[i + w - 1] + 4)
                    if (x + 1 < w) d = min(d, dist[i + w + 1] + 4)
                }
                dist[i] = d
            }
        }
        return dist
    }

    private fun nearestForegroundDistancePx(
        mask: BooleanArray,
        w: Int,
        h: Int,
        px: Int,
        py: Int
    ): Double {
        var bestSq = Int.MAX_VALUE
        val step = max(1, max(w, h) / 200)
        for (y in 0 until h step step) {
            val row = y * w
            for (x in 0 until w step step) {
                if (mask[row + x]) {
                    val dx = x - px
                    val dy = y - py
                    val sq = dx * dx + dy * dy
                    if (sq < bestSq) bestSq = sq
                }
            }
        }
        return if (bestSq == Int.MAX_VALUE) -1.0 else kotlin.math.sqrt(bestSq.toDouble())
    }
}
