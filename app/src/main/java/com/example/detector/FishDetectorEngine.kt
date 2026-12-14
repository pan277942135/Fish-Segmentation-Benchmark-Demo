package com.example.detector

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.RectF
import android.os.SystemClock
import com.example.benchmark.core.DetectorResult
import com.example.benchmark.core.PromptSource
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.objects.ObjectDetection
import com.google.mlkit.vision.objects.defaults.ObjectDetectorOptions
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Offline fish foreground detector & prompt generator.
 * Uses Google ML Kit Object Detection (bundled offline foreground localizer) with
 * deterministic border-contrast saliency fallback when ML Kit returns no candidate or is unavailable in JVM tests.
 */
class FishDetectorEngine {

    private val client by lazy {
        val options = ObjectDetectorOptions.Builder()
            .setDetectorMode(ObjectDetectorOptions.SINGLE_IMAGE_MODE)
            .build()
        ObjectDetection.getClient(options)
    }

    suspend fun detectOrUseFixedPrompt(
        bitmap: Bitmap,
        fixedManualPointNorm: Pair<Float, Float>? = null,
        fixedManualRoiNorm: RectF? = null
    ): DetectorResult = withContext(Dispatchers.Default) {
        val tDetectStart = SystemClock.elapsedRealtimeNanos()

        if (fixedManualPointNorm != null || fixedManualRoiNorm != null) {
            val roi = fixedManualRoiNorm ?: buildBoxAroundPoint(
                fixedManualPointNorm!!.first,
                fixedManualPointNorm.second,
                halfW = 0.34f,
                halfH = 0.24f
            )
            val expanded = expandBox(roi, marginFraction = 0.18f)
            val point = fixedManualPointNorm ?: Pair(roi.centerX(), roi.centerY())
            val tDetectEnd = SystemClock.elapsedRealtimeNanos()
            val tPromptEnd = SystemClock.elapsedRealtimeNanos()
            return@withContext DetectorResult(
                boundingBoxNorm = roi,
                expandedRoiNorm = expanded,
                promptPointNorm = point,
                confidence = 1.0f,
                source = PromptSource.FIXED_MANUAL_PROMPT,
                detectorDurationMs = (tDetectEnd - tDetectStart) / 1_000_000.0,
                promptGenDurationMs = (tPromptEnd - tDetectEnd) / 1_000_000.0,
                trackingLabel = "manual_fixed_prompt"
            )
        }

        val w = bitmap.width.coerceAtLeast(1)
        val h = bitmap.height.coerceAtLeast(1)

        var bestBoxNorm: RectF? = null
        var bestConf = 0f
        var source = PromptSource.MLKIT_OBJECT_DETECTOR
        var label = "foreground_object"

        try {
            val inputImage = InputImage.fromBitmap(bitmap, 0)
            val detected = Tasks.await(client.process(inputImage))
            if (detected.isNotEmpty()) {
                // Prefer the largest prominent object near the frame center (typical catch photo framing)
                val scored = detected.maxByOrNull { obj ->
                    val b = obj.boundingBox
                    val areaFrac = (b.width().toFloat() * b.height().toFloat()) / (w.toFloat() * h.toFloat())
                    val cx = b.exactCenterX() / w.toFloat()
                    val cy = b.exactCenterY() / h.toFloat()
                    val centerDist = abs(cx - 0.5f) + abs(cy - 0.5f)
                    areaFrac * (1.25f - centerDist.coerceIn(0f, 0.9f))
                }
                if (scored != null) {
                    val b = scored.boundingBox
                    bestBoxNorm = RectF(
                        (b.left.toFloat() / w).coerceIn(0f, 0.98f),
                        (b.top.toFloat() / h).coerceIn(0f, 0.98f),
                        (b.right.toFloat() / w).coerceIn(0.02f, 1f),
                        (b.bottom.toFloat() / h).coerceIn(0.02f, 1f)
                    )
                    bestConf = 0.85f
                    label = scored.labels.firstOrNull()?.text?.takeIf { it.isNotBlank() } ?: "mlkit_foreground"
                }
            }
        } catch (_: Throwable) {
            // ML Kit unavailable in headless Robolectric or failed to initialize; fall through to contrast saliency
        }

        if (bestBoxNorm == null) {
            source = PromptSource.CONTRAST_SALIENCY_FALLBACK
            bestBoxNorm = estimateBorderContrastBox(bitmap)
            bestConf = 0.65f
            label = "contrast_saliency_roi"
        }

        val tDetectEnd = SystemClock.elapsedRealtimeNanos()

        val promptPoint = Pair(
            bestBoxNorm.centerX().coerceIn(0.05f, 0.95f),
            bestBoxNorm.centerY().coerceIn(0.05f, 0.95f)
        )
        val expandedRoi = expandBox(bestBoxNorm, marginFraction = 0.18f)

        val tPromptEnd = SystemClock.elapsedRealtimeNanos()

        DetectorResult(
            boundingBoxNorm = bestBoxNorm,
            expandedRoiNorm = expandedRoi,
            promptPointNorm = promptPoint,
            confidence = bestConf,
            source = source,
            detectorDurationMs = (tDetectEnd - tDetectStart) / 1_000_000.0,
            promptGenDurationMs = (tPromptEnd - tDetectEnd) / 1_000_000.0,
            trackingLabel = label
        )
    }

    private fun estimateBorderContrastBox(bitmap: Bitmap): RectF {
        val sw = 96
        val sh = 96
        val small = Bitmap.createScaledBitmap(bitmap, sw, sh, true)
        val pixels = IntArray(sw * sh)
        small.getPixels(pixels, 0, sw, 0, 0, sw, sh)
        if (small != bitmap) small.recycle()

        // Compute mean border RGB color as background prior
        var br = 0.0
        var bg = 0.0
        var bb = 0.0
        var bCount = 0
        for (y in 0 until sh) {
            for (x in 0 until sw) {
                if (x < 4 || x >= sw - 4 || y < 4 || y >= sh - 4) {
                    val c = pixels[y * sw + x]
                    br += Color.red(c)
                    bg += Color.green(c)
                    bb += Color.blue(c)
                    bCount++
                }
            }
        }
        br /= bCount.coerceAtLeast(1)
        bg /= bCount.coerceAtLeast(1)
        bb /= bCount.coerceAtLeast(1)

        val scores = FloatArray(sw * sh)
        var maxScore = 1f
        for (y in 0 until sh) {
            for (x in 0 until sw) {
                val c = pixels[y * sw + x]
                val dr = Color.red(c) - br
                val dg = Color.green(c) - bg
                val db = Color.blue(c) - bb
                val dist = kotlin.math.sqrt(dr * dr + dg * dg + db * db).toFloat()
                // Center prior biases toward foreground subject
                val dx = (x.toFloat() / sw) - 0.5f
                val dy = (y.toFloat() / sh) - 0.5f
                val centerWeight = (1.15f - (dx * dx + dy * dy) * 1.4f).coerceIn(0.3f, 1.15f)
                val s = dist * centerWeight
                scores[y * sw + x] = s
                if (s > maxScore) maxScore = s
            }
        }

        val threshold = maxScore * 0.35f
        var minX = sw
        var minY = sh
        var maxX = 0
        var maxY = 0
        var hits = 0
        for (y in 4 until sh - 4) {
            for (x in 4 until sw - 4) {
                if (scores[y * sw + x] >= threshold) {
                    if (x < minX) minX = x
                    if (x > maxX) maxX = x
                    if (y < minY) minY = y
                    if (y > maxY) maxY = y
                    hits++
                }
            }
        }

        return if (hits >= 30 && maxX > minX + 6 && maxY > minY + 6) {
            RectF(
                (minX.toFloat() / sw).coerceIn(0.03f, 0.9f),
                (minY.toFloat() / sh).coerceIn(0.03f, 0.9f),
                ((maxX + 1).toFloat() / sw).coerceIn(0.1f, 0.97f),
                ((maxY + 1).toFloat() / sh).coerceIn(0.1f, 0.97f)
            )
        } else {
            RectF(0.12f, 0.20f, 0.88f, 0.80f)
        }
    }

    private fun expandBox(box: RectF, marginFraction: Float): RectF {
        val bw = box.width()
        val bh = box.height()
        val padX = bw * marginFraction
        val padY = bh * marginFraction
        return RectF(
            max(0f, box.left - padX),
            max(0f, box.top - padY),
            min(1f, box.right + padX),
            min(1f, box.bottom + padY)
        )
    }

    private fun buildBoxAroundPoint(cx: Float, cy: Float, halfW: Float, halfH: Float): RectF {
        return RectF(
            max(0.02f, cx - halfW),
            max(0.02f, cy - halfH),
            min(0.98f, cx + halfW),
            min(0.98f, cy + halfH)
        )
    }

    fun close() {
        try {
            client.close()
        } catch (_: Throwable) {
        }
    }
}
