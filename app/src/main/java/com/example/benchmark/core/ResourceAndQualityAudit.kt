package com.example.benchmark.core

import android.graphics.Bitmap
import android.os.SystemClock
import com.example.contour.ContourEngine
import com.example.mask.ProcessedMaskOutcome
import java.util.Collections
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
        val w = try {
            bitmap?.width ?: 0
        } catch (_: Throwable) {
            0
        }
        val h = try {
            bitmap?.height ?: 0
        } catch (_: Throwable) {
            0
        }
        val cfg = try {
            bitmap?.config?.name ?: "NULL"
        } catch (_: Throwable) {
            "UNKNOWN"
        }
        val recycledAfter = try {
            bitmap?.isRecycled ?: true
        } catch (_: Throwable) {
            true
        }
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

class NativeResourceCounter {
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
            postErrorHealth = postErrorHealth,
            notes = notes
        )
    }
}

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

        val promptDistPx = if (promptInside) {
            0.0
        } else {
            nearestForegroundDistancePx(mask, w, h, px, py)
        }

        val smoothness = contour?.let { computeBoundarySmoothness(it) } ?: 0.0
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
            refBoundaryF1 = computeBoundaryF1(mask, ref, w, h, tolerancePx = 2)
        }

        return SegmentationQualityMetrics(
            maskAreaRatio = maskOutcome.maskAreaRatio,
            largestComponentRatio = maskOutcome.largestComponentRatio,
            promptContainment = promptInside,
            promptDistancePx = promptDistPx,
            contourClosure = closure,
            boundarySmoothness = smoothness,
            referenceIou = refIou,
            referenceDice = refDice,
            referenceBoundaryF1 = refBoundaryF1
        )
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

    fun computeBoundarySmoothness(contour: ContourResult): Double {
        val pts = contour.pointsPixel
        if (pts.size < 4 || contour.perimeterPx <= 1e-6 || contour.areaPx <= 1e-6) return 0.0

        // Isoperimetric quotient (compactness) combined with normalized turning-angle smoothness
        val isoperimetric = ((4.0 * PI * contour.areaPx) / (contour.perimeterPx * contour.perimeterPx)).coerceIn(0.0, 1.0)

        var angleSum = 0.0
        var validAngles = 0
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
                val turn = acos(cosTheta) // 0 = straight, PI = sharp reversal
                angleSum += turn
                validAngles++
            }
        }
        val meanTurnNorm = if (validAngles > 0) (angleSum / validAngles) / PI else 1.0
        val angularRegularity = (1.0 - meanTurnNorm).coerceIn(0.0, 1.0)
        return (0.45 * isoperimetric + 0.55 * angularRegularity).coerceIn(0.0, 1.0)
    }

    private fun computeBoundaryF1(
        pred: BooleanArray,
        gt: BooleanArray,
        w: Int,
        h: Int,
        tolerancePx: Int
    ): Double {
        val predEdge = extractEdgePoints(pred, w, h)
        val gtEdge = extractEdgePoints(gt, w, h)
        if (predEdge.isEmpty() || gtEdge.isEmpty()) return 0.0

        val tolSq = tolerancePx * tolerancePx
        var predHits = 0
        for ((px, py) in predEdge) {
            if (gtEdge.any { (gx, gy) ->
                    val dx = px - gx
                    val dy = py - gy
                    dx * dx + dy * dy <= tolSq
                }
            ) predHits++
        }
        var gtHits = 0
        for ((gx, gy) in gtEdge) {
            if (predEdge.any { (px, py) ->
                    val dx = gx - px
                    val dy = gy - py
                    dx * dx + dy * dy <= tolSq
                }
            ) gtHits++
        }
        val prec = predHits.toDouble() / predEdge.size
        val rec = gtHits.toDouble() / gtEdge.size
        return if (prec + rec > 0.0) (2.0 * prec * rec) / (prec + rec) else 0.0
    }

    private fun extractEdgePoints(mask: BooleanArray, w: Int, h: Int): List<Pair<Int, Int>> {
        val out = mutableListOf<Pair<Int, Int>>()
        val step = max(1, max(w, h) / 256)
        for (y in 0 until h step step) {
            for (x in 0 until w step step) {
                val idx = y * w + x
                if (!mask[idx]) continue
                val onEdge = x == 0 || y == 0 || x >= w - step || y >= h - step ||
                    !mask[idx - 1] || !mask[idx + 1] || !mask[idx - w] || !mask[idx + w]
                if (onEdge) out.add(x to y)
            }
        }
        return out
    }
}
