package com.example

import com.example.models.u2netp.LetterboxRoiTransform
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class LetterboxGeometryUnitTest {

    private fun solidOneModelMask(inputSize: Int = 320): FloatArray =
        FloatArray(inputSize * inputSize) { 1.0f }

    @Test
    fun landscapeImageCenterRoiPadTopBottomAndInverseZeroBleed() {
        val plan = LetterboxRoiTransform.computePlan(
            origWidth = 1600,
            origHeight = 900,
            roiLeftNorm = 0.20f,
            roiTopNorm = 0.30f,
            roiRightNorm = 0.80f,
            roiBottomNorm = 0.70f
        )
        assertEquals(320, plan.validWidth)
        assertTrue("Landscape ROI should pad top and bottom", plan.padTop > 0 && plan.padBottom > 0)
        assertEquals(0, plan.padLeft)

        // Put high prob only inside padding zones (top/bottom) and 0 inside valid ROI region -> must NOT bleed into canvas
        val padOnlyMask = FloatArray(320 * 320) { idx ->
            val y = idx / 320
            if (y < plan.padTop || y >= plan.padTop + plan.validHeight) 0.99f else 0.0f
        }
        val canvas = LetterboxRoiTransform.inverseMapToCanvas(padOnlyMask, plan, isLetterbox = true)
        assertTrue("Letterbox padding must be cropped cleanly without bleeding", canvas.max() < 0.05f)
    }

    @Test
    fun portraitImageCenterRoiPadLeftRightAndInverseZeroBleed() {
        val plan = LetterboxRoiTransform.computePlan(
            origWidth = 900,
            origHeight = 1600,
            roiLeftNorm = 0.30f,
            roiTopNorm = 0.15f,
            roiRightNorm = 0.70f,
            roiBottomNorm = 0.85f
        )
        assertEquals(320, plan.validHeight)
        assertTrue("Portrait ROI should pad left and right", plan.padLeft > 0 && plan.padRight > 0)
        assertEquals(0, plan.padTop)

        val padOnlyMask = FloatArray(320 * 320) { idx ->
            val x = idx % 320
            if (x < plan.padLeft || x >= plan.padLeft + plan.validWidth) 0.99f else 0.0f
        }
        val canvas = LetterboxRoiTransform.inverseMapToCanvas(padOnlyMask, plan, isLetterbox = true)
        assertTrue("Horizontal letterbox padding must not bleed into canvas", canvas.max() < 0.05f)
    }

    @Test
    fun squareRoiExactFitZeroPadding() {
        val plan = LetterboxRoiTransform.computePlan(
            origWidth = 1000,
            origHeight = 1000,
            roiLeftNorm = 0.25f,
            roiTopNorm = 0.25f,
            roiRightNorm = 0.75f,
            roiBottomNorm = 0.75f
        )
        assertEquals(320, plan.validWidth)
        assertEquals(320, plan.validHeight)
        assertEquals(0, plan.padLeft)
        assertEquals(0, plan.padTop)
        assertEquals(0, plan.padRight)
        assertEquals(0, plan.padBottom)
    }

    @Test
    fun leftBorderClippedRoiMaintainsBoundaryAlignment() {
        val plan = LetterboxRoiTransform.computePlan(
            origWidth = 1280,
            origHeight = 720,
            roiLeftNorm = 0.0f,
            roiTopNorm = 0.2f,
            roiRightNorm = 0.55f,
            roiBottomNorm = 0.8f
        )
        assertEquals(0, plan.roiPxLeft)
        assertEquals(0, plan.dstX0)
        val canvas = LetterboxRoiTransform.inverseMapToCanvas(solidOneModelMask(), plan, isLetterbox = true)
        val midY = (plan.dstY0 + plan.dstY1) / 2
        assertEquals(1.0f, canvas[midY * plan.canvasWidth], 0.01f)
        assertEquals(0.0f, canvas[midY * plan.canvasWidth + (plan.dstX1 + 2).coerceAtMost(plan.canvasWidth - 1)], 0.01f)
    }

    @Test
    fun rightBorderClippedRoiMaintainsBoundaryAlignment() {
        val plan = LetterboxRoiTransform.computePlan(
            origWidth = 1280,
            origHeight = 720,
            roiLeftNorm = 0.45f,
            roiTopNorm = 0.2f,
            roiRightNorm = 1.0f,
            roiBottomNorm = 0.8f
        )
        assertEquals(plan.canvasWidth, plan.dstX1)
        val canvas = LetterboxRoiTransform.inverseMapToCanvas(solidOneModelMask(), plan, isLetterbox = true)
        val midY = (plan.dstY0 + plan.dstY1) / 2
        assertEquals(1.0f, canvas[midY * plan.canvasWidth + (plan.canvasWidth - 1)], 0.01f)
        assertEquals(0.0f, canvas[midY * plan.canvasWidth + (plan.dstX0 - 2).coerceAtLeast(0)], 0.01f)
    }

    @Test
    fun topBorderClippedRoiMaintainsBoundaryAlignment() {
        val plan = LetterboxRoiTransform.computePlan(
            origWidth = 1280,
            origHeight = 720,
            roiLeftNorm = 0.2f,
            roiTopNorm = 0.0f,
            roiRightNorm = 0.8f,
            roiBottomNorm = 0.5f
        )
        assertEquals(0, plan.roiPxTop)
        assertEquals(0, plan.dstY0)
        val canvas = LetterboxRoiTransform.inverseMapToCanvas(solidOneModelMask(), plan, isLetterbox = true)
        val midX = (plan.dstX0 + plan.dstX1) / 2
        assertEquals(1.0f, canvas[midX], 0.01f)
    }

    @Test
    fun bottomBorderClippedRoiMaintainsBoundaryAlignment() {
        val plan = LetterboxRoiTransform.computePlan(
            origWidth = 1280,
            origHeight = 720,
            roiLeftNorm = 0.2f,
            roiTopNorm = 0.5f,
            roiRightNorm = 0.8f,
            roiBottomNorm = 1.0f
        )
        assertEquals(plan.canvasHeight, plan.dstY1)
        val canvas = LetterboxRoiTransform.inverseMapToCanvas(solidOneModelMask(), plan, isLetterbox = true)
        val midX = (plan.dstX0 + plan.dstX1) / 2
        assertEquals(1.0f, canvas[(plan.canvasHeight - 1) * plan.canvasWidth + midX], 0.01f)
    }

    @Test
    fun oddDimensionPaddingAlignmentSumsExactlyTo320() {
        val plan = LetterboxRoiTransform.computePlan(
            origWidth = 1001,
            origHeight = 777,
            roiLeftNorm = 0.13f,
            roiTopNorm = 0.17f,
            roiRightNorm = 0.89f,
            roiBottomNorm = 0.71f
        )
        assertEquals(320, plan.padLeft + plan.validWidth + plan.padRight)
        assertEquals(320, plan.padTop + plan.validHeight + plan.padBottom)
        // Odd pad remainder must go to right/bottom without dropping 1 pixel
        assertTrue(abs(plan.padRight - plan.padLeft) <= 1)
        assertTrue(abs(plan.padBottom - plan.padTop) <= 1)
    }

    @Test
    fun nonIntegerScaleFactorRoundTripWithinSubPixel() {
        val plan = LetterboxRoiTransform.computePlan(
            origWidth = 1366,
            origHeight = 911,
            roiLeftNorm = 0.14f,
            roiTopNorm = 0.22f,
            roiRightNorm = 0.86f,
            roiBottomNorm = 0.78f
        )
        val testPoints = listOf(
            plan.dstX0 + plan.dstRoiWidth * 0.25f to plan.dstY0 + plan.dstRoiHeight * 0.30f,
            plan.dstX0 + plan.dstRoiWidth * 0.50f to plan.dstY0 + plan.dstRoiHeight * 0.50f,
            plan.dstX0 + plan.dstRoiWidth * 0.85f to plan.dstY0 + plan.dstRoiHeight * 0.75f
        )
        testPoints.forEach { (cx, cy) ->
            val (mx, my) = LetterboxRoiTransform.mapCanvasCoordToModelInput(cx, cy, plan, isLetterbox = true)
            val (rx, ry) = LetterboxRoiTransform.mapModelInputCoordToCanvas(mx, my, plan, isLetterbox = true)
            assertEquals("Round-trip X mismatch", cx, rx, 0.01f)
            assertEquals("Round-trip Y mismatch", cy, ry, 0.01f)
        }
    }

    @Test
    fun extremeAspectRatioWidePanoramicFishInverseMapsCleanly() {
        val plan = LetterboxRoiTransform.computePlan(
            origWidth = 2400,
            origHeight = 600,
            roiLeftNorm = 0.05f,
            roiTopNorm = 0.35f,
            roiRightNorm = 0.95f,
            roiBottomNorm = 0.65f
        )
        assertEquals(320, plan.validWidth)
        assertTrue("Extreme wide ROI should have small validHeight", plan.validHeight in 20..50)
        assertEquals(320, plan.padTop + plan.validHeight + plan.padBottom)

        val mask = FloatArray(320 * 320) { idx ->
            val y = idx / 320
            if (y in plan.padTop until (plan.padTop + plan.validHeight)) 0.88f else 0f
        }
        val canvas = LetterboxRoiTransform.inverseMapToCanvas(mask, plan, isLetterbox = true)
        val insideY = (plan.dstY0 + plan.dstY1) / 2
        val insideX = (plan.dstX0 + plan.dstX1) / 2
        assertEquals(0.88f, canvas[insideY * plan.canvasWidth + insideX], 0.02f)
        assertEquals(0.0f, canvas[0], 0.01f)
    }

    @Test
    fun tinyMinimumRoiClampsSafelyWithoutCrash() {
        val plan = LetterboxRoiTransform.computePlan(
            origWidth = 800,
            origHeight = 600,
            roiLeftNorm = 0.50f,
            roiTopNorm = 0.50f,
            roiRightNorm = 0.501f,
            roiBottomNorm = 0.501f
        )
        assertTrue(plan.roiPxWidth >= 2)
        assertTrue(plan.roiPxHeight >= 2)
        assertTrue(plan.validWidth >= 1 && plan.validHeight >= 1)
        val canvas = LetterboxRoiTransform.inverseMapToCanvas(solidOneModelMask(), plan, isLetterbox = true)
        assertEquals(plan.canvasWidth * plan.canvasHeight, canvas.size)
        assertTrue(canvas.max() > 0.9f)
    }

    @Test
    fun fullImageRoiInverseMapsEntireCanvasWithoutLoss() {
        val plan = LetterboxRoiTransform.computePlan(
            origWidth = 1024,
            origHeight = 512,
            roiLeftNorm = 0.0f,
            roiTopNorm = 0.0f,
            roiRightNorm = 1.0f,
            roiBottomNorm = 1.0f
        )
        assertEquals(0, plan.dstX0)
        assertEquals(0, plan.dstY0)
        assertEquals(plan.canvasWidth, plan.dstX1)
        assertEquals(plan.canvasHeight, plan.dstY1)
        val canvas = LetterboxRoiTransform.inverseMapToCanvas(solidOneModelMask(), plan, isLetterbox = true)
        assertTrue("All canvas pixels should be populated for full-image ROI", canvas.min() > 0.95f)
    }

    @Test
    fun stretchVsLetterboxCoordinateMappingsDifferForNonSquareRoi() {
        val plan = LetterboxRoiTransform.computePlan(
            origWidth = 1600,
            origHeight = 900,
            roiLeftNorm = 0.10f,
            roiTopNorm = 0.30f,
            roiRightNorm = 0.90f,
            roiBottomNorm = 0.60f
        )
        val cx = plan.dstX0 + plan.dstRoiWidth * 0.5f
        val cy = plan.dstY0 + plan.dstRoiHeight * 0.25f
        val (_, stretchY) = LetterboxRoiTransform.mapCanvasCoordToModelInput(cx, cy, plan, isLetterbox = false)
        val (_, letterboxY) = LetterboxRoiTransform.mapCanvasCoordToModelInput(cx, cy, plan, isLetterbox = true)

        assertEquals(80f, stretchY, 0.5f)
        assertEquals(plan.padTop + 0.25f * plan.validHeight, letterboxY, 0.5f)
        assertTrue("Letterbox Y coordinate must respect padTop offset", abs(stretchY - letterboxY) > 30f)
    }
}
