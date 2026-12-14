package com.example.contour

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import com.example.benchmark.core.BitmapLifecycleTracker
import com.example.benchmark.core.ContourPoint
import com.example.benchmark.core.ContourResult
import com.example.benchmark.core.DetectorResult
import com.example.benchmark.core.NativeResourceCounter
import com.example.benchmark.core.QualityMetricsCalculator
import com.example.mask.ProcessedMaskOutcome
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max

/**
 * Generates real closed outer fish contours from the processed binary mask using Moore-Neighbor boundary tracing
 * and Douglas-Peucker polygon simplification. Never falls back to rectangles or fixed templates.
 */
class ContourEngine {

    // 8-connectivity clockwise offsets: N, NE, E, SE, S, SW, W, NW
    private val dx = intArrayOf(0, 1, 1, 1, 0, -1, -1, -1)
    private val dy = intArrayOf(-1, -1, 0, 1, 1, 1, 0, -1)

    fun extractContour(maskOutcome: ProcessedMaskOutcome): ContourResult? {
        val w = maskOutcome.width
        val h = maskOutcome.height
        val mask = maskOutcome.binaryMask

        // Pad by 1px false border so edge-touching fish contours always form a clean closed boundary
        val pw = w + 2
        val ph = h + 2
        fun isFg(px: Int, py: Int): Boolean {
            if (px <= 0 || py <= 0 || px > w || py > h) return false
            return mask[(py - 1) * w + (px - 1)]
        }

        var startX = -1
        var startY = -1
        outer@ for (py in 1..ph - 2) {
            for (px in 1..pw - 2) {
                if (isFg(px, py)) {
                    startX = px
                    startY = py
                    break@outer
                }
            }
        }
        if (startX == -1) return null

        val boundary = ArrayList<ContourPoint>(1024)
        var cx = startX
        var cy = startY
        var backDir = 6
        val maxSteps = (w + h) * 8 + 4096
        var steps = 0

        boundary.add(ContourPoint((cx - 1).toFloat(), (cy - 1).toFloat()))

        var firstStepDir = -1
        while (steps < maxSteps) {
            steps++
            var foundNext = false
            for (offset in 1..8) {
                val dir = (backDir + offset) % 8
                val nx = cx + dx[dir]
                val ny = cy + dy[dir]
                if (isFg(nx, ny)) {
                    if (cx == startX && cy == startY && firstStepDir == dir && boundary.size > 3) {
                        foundNext = false
                        break
                    }
                    if (cx == startX && cy == startY && firstStepDir == -1) {
                        firstStepDir = dir
                    }
                    backDir = (dir + 4) % 8
                    cx = nx
                    cy = ny
                    boundary.add(ContourPoint((cx - 1).toFloat(), (cy - 1).toFloat()))
                    foundNext = true
                    break
                }
            }
            if (!foundNext) break
        }

        if (boundary.size < 6) return null

        val firstPt = boundary.first()
        val lastPt = boundary.last()
        val closureGapPx = hypot((lastPt.x - firstPt.x).toDouble(), (lastPt.y - firstPt.y).toDouble())
        val isBoundaryClosed = closureGapPx <= 2.5

        val epsilon = max(1.2f, max(w, h) * 0.0022f)
        val simplified = simplifyClosedPolygon(boundary, epsilon)
        if (simplified.size < 4) return null

        val perimeter = computePerimeter(simplified)
        val area = computeShoelaceArea(simplified)
        val normalized = simplified.map {
            ContourPoint(
                (it.x / w.toFloat()).coerceIn(0f, 1f),
                (it.y / h.toFloat()).coerceIn(0f, 1f)
            )
        }

        val partial = ContourResult(
            pointsNormalized = normalized,
            pointsPixel = simplified,
            perimeterPx = perimeter,
            areaPx = area,
            maskAreaRatio = maskOutcome.maskAreaRatio,
            componentCountBeforeFilter = maskOutcome.componentCountBeforeFilter,
            boundaryClosed = isBoundaryClosed && area > 0.0
        )
        val breakdown = QualityMetricsCalculator.computeBoundaryBreakdown(partial)
        return partial.copy(
            boundaryRoughness = breakdown.boundaryRoughness,
            curvatureVariation = breakdown.curvatureVariation,
            compactness = breakdown.compactness,
            boundarySmoothness = breakdown.boundarySmoothness
        )
    }

    fun renderOverlayBitmap(
        original: Bitmap,
        maskOutcome: ProcessedMaskOutcome,
        contour: ContourResult,
        detector: DetectorResult,
        tracker: BitmapLifecycleTracker? = null,
        nativeCounter: NativeResourceCounter? = null
    ): Bitmap {
        check(!original.isRecycled) {
            "Can't render contour overlay: caller original Bitmap (${original.width}x${original.height}) was already recycled"
        }
        tracker?.record(
            stage = "CONTOUR_OVERLAY",
            owner = "ContourEngine",
            bitmap = original,
            recycledBefore = original.isRecycled,
            action = "COPY_ORIGINAL_FOR_OVERLAY",
            note = "original verified intact"
        )

        val w = original.width
        val h = original.height
        val out = original.copy(Bitmap.Config.ARGB_8888, true)
        nativeCounter?.tempBitmapsCreated?.incrementAndGet()
        tracker?.record(
            stage = "CONTOUR_OVERLAY",
            owner = "BenchmarkRunArtifacts",
            bitmap = out,
            recycledBefore = false,
            action = "CREATE_OVERLAY_BITMAP",
            note = "mutable ARGB_8888 overlay"
        )
        val canvas = Canvas(out)

        // Draw translucent cyan mask tint directly over foreground pixels
        val tintPixels = IntArray(w * h)
        val mask = maskOutcome.binaryMask
        val tintColor = Color.argb(92, 0, 212, 255)
        for (i in 0 until w * h) {
            if (mask[i]) tintPixels[i] = tintColor
        }
        val tintBitmap = Bitmap.createBitmap(tintPixels, w, h, Bitmap.Config.ARGB_8888)
        nativeCounter?.onTempBitmapCreated(tintBitmap, "ContourEngine mask tint overlay")
        try {
            canvas.drawBitmap(tintBitmap, 0f, 0f, null)
        } finally {
            nativeCounter?.safeRecycleTempBitmap(
                bmp = tintBitmap,
                callerOwned = original,
                tracker = tracker,
                stage = "CONTOUR_OVERLAY",
                owner = "ContourEngine"
            ) ?: run {
                if (!tintBitmap.isRecycled) tintBitmap.recycle()
            }
        }

        val path = Path()
        contour.pointsPixel.forEachIndexed { idx, pt ->
            if (idx == 0) path.moveTo(pt.x, pt.y) else path.lineTo(pt.x, pt.y)
        }
        path.close()

        val strokeWidth = max(3f, max(w, h) * 0.0055f)
        val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            color = Color.argb(140, 0, 212, 255)
            this.strokeWidth = strokeWidth * 2.4f
            strokeJoin = Paint.Join.ROUND
            strokeCap = Paint.Cap.ROUND
        }
        val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            color = Color.rgb(24, 226, 153)
            this.strokeWidth = strokeWidth
            strokeJoin = Paint.Join.ROUND
            strokeCap = Paint.Cap.ROUND
        }
        canvas.drawPath(path, glowPaint)
        canvas.drawPath(path, linePaint)

        val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            color = Color.argb(180, 255, 183, 77)
            this.strokeWidth = max(2f, strokeWidth * 0.55f)
        }
        val detRect = RectF(
            detector.boundingBoxNorm.left * w,
            detector.boundingBoxNorm.top * h,
            detector.boundingBoxNorm.right * w,
            detector.boundingBoxNorm.bottom * h
        )
        canvas.drawRect(detRect, boxPaint)

        val px = detector.promptPointNorm.first * w
        val py = detector.promptPointNorm.second * h
        val r = max(6f, strokeWidth * 1.8f)
        val ptFill = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = Color.rgb(255, 82, 82)
        }
        val ptRing = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            color = Color.WHITE
            this.strokeWidth = max(2f, strokeWidth * 0.5f)
        }
        canvas.drawCircle(px, py, r, ptFill)
        canvas.drawCircle(px, py, r, ptRing)

        return out
    }

    private fun simplifyClosedPolygon(pts: List<ContourPoint>, epsilon: Float): List<ContourPoint> {
        if (pts.size <= 8) return pts
        val mid = pts.size / 2
        val firstHalf = douglasPeucker(pts.subList(0, mid + 1), epsilon)
        val secondHalf = douglasPeucker(pts.subList(mid, pts.size) + pts.first(), epsilon)
        val combined = ArrayList<ContourPoint>(firstHalf.size + secondHalf.size)
        combined.addAll(firstHalf)
        if (secondHalf.size > 2) {
            combined.addAll(secondHalf.subList(1, secondHalf.size - 1))
        }
        return combined
    }

    private fun douglasPeucker(pts: List<ContourPoint>, epsilon: Float): List<ContourPoint> {
        if (pts.size < 3) return pts
        var maxDist = 0f
        var index = 0
        val start = pts.first()
        val end = pts.last()
        for (i in 1 until pts.size - 1) {
            val d = pointLineDistance(pts[i], start, end)
            if (d > maxDist) {
                maxDist = d
                index = i
            }
        }
        return if (maxDist > epsilon) {
            val left = douglasPeucker(pts.subList(0, index + 1), epsilon)
            val right = douglasPeucker(pts.subList(index, pts.size), epsilon)
            left.dropLast(1) + right
        } else {
            listOf(start, end)
        }
    }

    private fun pointLineDistance(p: ContourPoint, a: ContourPoint, b: ContourPoint): Float {
        val dx = b.x - a.x
        val dy = b.y - a.y
        val lenSq = dx * dx + dy * dy
        if (lenSq < 1e-6f) return hypot(p.x - a.x, p.y - a.y)
        val num = abs(dy * p.x - dx * p.y + b.x * a.y - b.y * a.x)
        return num / kotlin.math.sqrt(lenSq)
    }

    private fun computePerimeter(pts: List<ContourPoint>): Double {
        if (pts.size < 2) return 0.0
        var sum = 0.0
        for (i in pts.indices) {
            val a = pts[i]
            val b = pts[(i + 1) % pts.size]
            sum += hypot((b.x - a.x).toDouble(), (b.y - a.y).toDouble())
        }
        return sum
    }

    private fun computeShoelaceArea(pts: List<ContourPoint>): Double {
        if (pts.size < 3) return 0.0
        var area = 0.0
        for (i in pts.indices) {
            val a = pts[i]
            val b = pts[(i + 1) % pts.size]
            area += (a.x.toDouble() * b.y.toDouble()) - (b.x.toDouble() * a.y.toDouble())
        }
        return abs(area) * 0.5
    }
}
