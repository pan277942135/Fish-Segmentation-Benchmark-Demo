package com.example.models.u2netp

import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class LetterboxPlan(
    val origWidth: Int,
    val origHeight: Int,
    val roiPxLeft: Int,
    val roiPxTop: Int,
    val roiPxWidth: Int,
    val roiPxHeight: Int,
    val modelInputSize: Int,
    val scale: Float,
    val validWidth: Int,
    val validHeight: Int,
    val padLeft: Int,
    val padTop: Int,
    val padRight: Int,
    val padBottom: Int,
    val canvasWidth: Int,
    val canvasHeight: Int,
    val dstX0: Int,
    val dstY0: Int,
    val dstX1: Int,
    val dstY1: Int
) {
    val dstRoiWidth: Int get() = (dstX1 - dstX0).coerceAtLeast(1)
    val dstRoiHeight: Int get() = (dstY1 - dstY0).coerceAtLeast(1)
}

/**
 * Pure-math geometry engine for Model C (U²-NetP 320x320) ROI cropping, aspect-preserving Letterbox padding,
 * padding crop removal, and inverse coordinate/probability mapping back onto the full canvas.
 */
object LetterboxRoiTransform {

    fun computePlan(
        origWidth: Int,
        origHeight: Int,
        roiLeftNorm: Float,
        roiTopNorm: Float,
        roiRightNorm: Float,
        roiBottomNorm: Float,
        modelInputSize: Int = 320,
        canvasMax: Float = 512f
    ): LetterboxPlan {
        val safeW = origWidth.coerceAtLeast(2)
        val safeH = origHeight.coerceAtLeast(2)
        val clampedL = roiLeftNorm.coerceIn(0f, 0.995f)
        val clampedT = roiTopNorm.coerceIn(0f, 0.995f)
        val clampedR = roiRightNorm.coerceIn(clampedL + 0.001f, 1f)
        val clampedB = roiBottomNorm.coerceIn(clampedT + 0.001f, 1f)

        val rx = (clampedL * safeW).toInt().coerceIn(0, safeW - 2)
        val ry = (clampedT * safeH).toInt().coerceIn(0, safeH - 2)
        val rw = ((clampedR * safeW).roundToInt() - rx).coerceIn(2, safeW - rx)
        val rh = ((clampedB * safeH).roundToInt() - ry).coerceIn(2, safeH - ry)

        val scale = min(modelInputSize.toFloat() / rw.toFloat(), modelInputSize.toFloat() / rh.toFloat())
        val validW = (rw * scale).roundToInt().coerceIn(1, modelInputSize)
        val validH = (rh * scale).roundToInt().coerceIn(1, modelInputSize)
        val padLeft = (modelInputSize - validW) / 2
        val padTop = (modelInputSize - validH) / 2
        val padRight = modelInputSize - validW - padLeft
        val padBottom = modelInputSize - validH - padTop

        val canvasScale = min(1f, canvasMax / max(safeW, safeH).toFloat())
        val canvasW = (safeW * canvasScale).roundToInt().coerceAtLeast(32)
        val canvasH = (safeH * canvasScale).roundToInt().coerceAtLeast(32)

        val dstX0 = (clampedL * canvasW).roundToInt().coerceIn(0, canvasW - 1)
        val dstY0 = (clampedT * canvasH).roundToInt().coerceIn(0, canvasH - 1)
        val dstX1 = (clampedR * canvasW).roundToInt().coerceIn(dstX0 + 1, canvasW)
        val dstY1 = (clampedB * canvasH).roundToInt().coerceIn(dstY0 + 1, canvasH)

        return LetterboxPlan(
            origWidth = safeW,
            origHeight = safeH,
            roiPxLeft = rx,
            roiPxTop = ry,
            roiPxWidth = rw,
            roiPxHeight = rh,
            modelInputSize = modelInputSize,
            scale = scale,
            validWidth = validW,
            validHeight = validH,
            padLeft = padLeft,
            padTop = padTop,
            padRight = padRight,
            padBottom = padBottom,
            canvasWidth = canvasW,
            canvasHeight = canvasH,
            dstX0 = dstX0,
            dstY0 = dstY0,
            dstX1 = dstX1,
            dstY1 = dstY1
        )
    }

    /**
     * Removes letterbox padding when [isLetterbox] is true and bilinearly inverse-maps the valid region
     * back into the ROI rectangle on the full [LetterboxPlan.canvasWidth] x [LetterboxPlan.canvasHeight] grid.
     */
    fun inverseMapToCanvas(
        modelProbs: FloatArray,
        plan: LetterboxPlan,
        isLetterbox: Boolean
    ): FloatArray {
        val inputSize = plan.modelInputSize
        val canvasW = plan.canvasWidth
        val canvasH = plan.canvasHeight
        val fullCanvas = FloatArray(canvasW * canvasH)

        val srcXMin = if (isLetterbox) plan.padLeft else 0
        val srcYMin = if (isLetterbox) plan.padTop else 0
        val srcValidW = if (isLetterbox) plan.validWidth else inputSize
        val srcValidH = if (isLetterbox) plan.validHeight else inputSize
        val dstRoiW = plan.dstRoiWidth
        val dstRoiH = plan.dstRoiHeight

        for (y in 0 until dstRoiH) {
            val localY = ((y + 0.5f) * srcValidH / dstRoiH - 0.5f).coerceIn(0f, (srcValidH - 1).toFloat())
            val syAbs = (srcYMin + localY).coerceIn(0f, (inputSize - 1).toFloat())
            val sy0 = syAbs.toInt()
            val sy1 = min(sy0 + 1, srcYMin + srcValidH - 1).coerceIn(0, inputSize - 1)
            val wy = syAbs - sy0
            val dstRow = (plan.dstY0 + y) * canvasW
            for (x in 0 until dstRoiW) {
                val localX = ((x + 0.5f) * srcValidW / dstRoiW - 0.5f).coerceIn(0f, (srcValidW - 1).toFloat())
                val sxAbs = (srcXMin + localX).coerceIn(0f, (inputSize - 1).toFloat())
                val sx0 = sxAbs.toInt()
                val sx1 = min(sx0 + 1, srcXMin + srcValidW - 1).coerceIn(0, inputSize - 1)
                val wx = sxAbs - sx0
                val v00 = modelProbs[sy0 * inputSize + sx0]
                val v10 = modelProbs[sy0 * inputSize + sx1]
                val v01 = modelProbs[sy1 * inputSize + sx0]
                val v11 = modelProbs[sy1 * inputSize + sx1]
                val top = v00 + (v10 - v00) * wx
                val bot = v01 + (v11 - v01) * wx
                fullCanvas[dstRow + plan.dstX0 + x] = top + (bot - top) * wy
            }
        }
        return fullCanvas
    }

    fun mapCanvasCoordToModelInput(
        canvasX: Float,
        canvasY: Float,
        plan: LetterboxPlan,
        isLetterbox: Boolean
    ): Pair<Float, Float> {
        val srcXMin = if (isLetterbox) plan.padLeft.toFloat() else 0f
        val srcYMin = if (isLetterbox) plan.padTop.toFloat() else 0f
        val srcValidW = if (isLetterbox) plan.validWidth.toFloat() else plan.modelInputSize.toFloat()
        val srcValidH = if (isLetterbox) plan.validHeight.toFloat() else plan.modelInputSize.toFloat()

        val u = ((canvasX - plan.dstX0) / plan.dstRoiWidth.toFloat()).coerceIn(0f, 1f)
        val v = ((canvasY - plan.dstY0) / plan.dstRoiHeight.toFloat()).coerceIn(0f, 1f)
        return Pair(srcXMin + u * srcValidW, srcYMin + v * srcValidH)
    }

    fun mapModelInputCoordToCanvas(
        modelX: Float,
        modelY: Float,
        plan: LetterboxPlan,
        isLetterbox: Boolean
    ): Pair<Float, Float> {
        val srcXMin = if (isLetterbox) plan.padLeft.toFloat() else 0f
        val srcYMin = if (isLetterbox) plan.padTop.toFloat() else 0f
        val srcValidW = if (isLetterbox) plan.validWidth.toFloat() else plan.modelInputSize.toFloat()
        val srcValidH = if (isLetterbox) plan.validHeight.toFloat() else plan.modelInputSize.toFloat()

        val u = ((modelX - srcXMin) / srcValidW).coerceIn(0f, 1f)
        val v = ((modelY - srcYMin) / srcValidH).coerceIn(0f, 1f)
        return Pair(plan.dstX0 + u * plan.dstRoiWidth.toFloat(), plan.dstY0 + v * plan.dstRoiHeight.toFloat())
    }
}
