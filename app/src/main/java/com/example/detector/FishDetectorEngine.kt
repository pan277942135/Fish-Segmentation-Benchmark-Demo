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
import java.util.UUID
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Offline fish foreground detector & prompt generator.
 * Explicitly separates FIXED_PROMPT_CONTROL vs AUTO_DETECT_END_TO_END,
 * and marks any ML Kit failure/empty result explicitly as DETECTOR_FALLBACK.
 */
class FishDetectorEngine {

    private val client by lazy {
        val options = ObjectDetectorOptions.Builder()
            .setDetectorMode(ObjectDetectorOptions.SINGLE_IMAGE_MODE)
            .build()
        ObjectDetection.getClient(options)
    }

    fun buildFixedControlPrompt(
        fixedManualPointNorm: Pair<Float, Float>? = null,
        fixedManualRoiNorm: RectF? = null,
        roiVerifiedByUser: Boolean = false,
        sharedAcrossModels: Boolean = true
    ): DetectorResult {
        val tStart = SystemClock.elapsedRealtimeNanos()
        val hasCustomPrompt = fixedManualPointNorm != null || fixedManualRoiNorm != null
        val roi = fixedManualRoiNorm ?: if (fixedManualPointNorm != null) {
            buildBoxAroundPoint(
                fixedManualPointNorm.first,
                fixedManualPointNorm.second,
                halfW = 0.34f,
                halfH = 0.24f
            )
        } else {
            RectF(0.14f, 0.22f, 0.86f, 0.78f)
        }
        val expanded = expandBox(roi, marginFraction = 0.18f)
        val point = fixedManualPointNorm ?: Pair(roi.centerX(), roi.centerY())
        val isVerified = roiVerifiedByUser
        val roiSource = when {
            isVerified -> "USER_MANUAL_CONFIRMED"
            hasCustomPrompt -> "CUSTOM_UNVERIFIED_ROI"
            else -> "DEFAULT_UNVERIFIED_ROI"
        }
        val confirmationStatus = if (isVerified) "ROI_CONFIRMED" else "ROI_UNVERIFIED"
        val tEnd = SystemClock.elapsedRealtimeNanos()
        return DetectorResult(
            detectorRunId = "det_fixed_${UUID.randomUUID().toString().take(8)}",
            detectorStatus = "FIXED_CONTROL_ROI",
            fallbackReason = null,
            boundingBoxNorm = roi,
            expandedRoiNorm = expanded,
            promptPointNorm = point,
            confidence = 1.0f,
            source = PromptSource.FIXED_MANUAL_PROMPT,
            detectorDurationMs = 0.0,
            promptGenDurationMs = (tEnd - tStart) / 1_000_000.0,
            trackingLabel = "fixed_control_prompt",
            sharedAcrossModels = sharedAcrossModels,
            roiSource = roiSource,
            roiConfirmationStatus = confirmationStatus
        )
    }

    suspend fun detectAutoOnce(
        bitmap: Bitmap,
        sharedAcrossModels: Boolean = false
    ): DetectorResult = withContext(Dispatchers.Default) {
        val tDetectStart = SystemClock.elapsedRealtimeNanos()
        val detRunId = "det_auto_${UUID.randomUUID().toString().take(8)}"

        val w = bitmap.width.coerceAtLeast(1)
        val h = bitmap.height.coerceAtLeast(1)

        var bestBoxNorm: RectF? = null
        var bestConf = 0f
        var source = PromptSource.MLKIT_OBJECT_DETECTOR
        var status = "MLKIT_SUCCESS"
        var fallbackReason: String? = null
        var label = "mlkit_foreground"

        try {
            val inputImage = InputImage.fromBitmap(bitmap, 0)
            val detected = Tasks.await(client.process(inputImage))
            if (detected.isNotEmpty()) {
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
                } else {
                    fallbackReason = "ML Kit returned empty candidates"
                }
            } else {
                fallbackReason = "ML Kit detected 0 objects"
            }
        } catch (t: Throwable) {
            fallbackReason = "ML Kit failed: ${t.javaClass.simpleName}: ${t.message}"
        }

        if (bestBoxNorm == null) {
            source = PromptSource.DETECTOR_FALLBACK
            status = "DETECTOR_FALLBACK"
            bestBoxNorm = estimateBorderContrastBox(bitmap)
            bestConf = 0.65f
            label = "detector_fallback_contrast_roi"
        }

        val tDetectEnd = SystemClock.elapsedRealtimeNanos()
        val promptPoint = Pair(
            bestBoxNorm.centerX().coerceIn(0.05f, 0.95f),
            bestBoxNorm.centerY().coerceIn(0.05f, 0.95f)
        )
        val expandedRoi = expandBox(bestBoxNorm, marginFraction = 0.18f)
        val tPromptEnd = SystemClock.elapsedRealtimeNanos()

        val roiSourceLabel = if (source == PromptSource.DETECTOR_FALLBACK) "DETECTOR_FALLBACK" else "AUTO_MLKIT_DETECTOR"
        val confirmLabel = if (source == PromptSource.DETECTOR_FALLBACK) "ROI_UNVERIFIED" else "AUTO_DETECTED"

        DetectorResult(
            detectorRunId = detRunId,
            detectorStatus = status,
            fallbackReason = fallbackReason,
            boundingBoxNorm = bestBoxNorm,
            expandedRoiNorm = expandedRoi,
            promptPointNorm = promptPoint,
            confidence = bestConf,
            source = source,
            detectorDurationMs = (tDetectEnd - tDetectStart) / 1_000_000.0,
            promptGenDurationMs = (tPromptEnd - tDetectEnd) / 1_000_000.0,
            trackingLabel = label,
            sharedAcrossModels = sharedAcrossModels,
            roiSource = roiSourceLabel,
            roiConfirmationStatus = confirmLabel
        )
    }

    suspend fun detectOrUseFixedPrompt(
        bitmap: Bitmap,
        fixedManualPointNorm: Pair<Float, Float>? = null,
        fixedManualRoiNorm: RectF? = null,
        roiVerifiedByUser: Boolean = false
    ): DetectorResult {
        return if (fixedManualPointNorm != null || fixedManualRoiNorm != null) {
            buildFixedControlPrompt(fixedManualPointNorm, fixedManualRoiNorm, roiVerifiedByUser, sharedAcrossModels = false)
        } else {
            detectAutoOnce(bitmap, sharedAcrossModels = false)
        }
    }

    private fun estimateBorderContrastBox(bitmap: Bitmap): RectF {
        val sw = 96
        val sh = 96
        val small = Bitmap.createScaledBitmap(bitmap, sw, sh, true)
        val pixels = IntArray(sw * sh)
        try {
            small.getPixels(pixels, 0, sw, 0, 0, sw, sh)
        } finally {
            if (small !== bitmap && !small.isRecycled) small.recycle()
        }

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
