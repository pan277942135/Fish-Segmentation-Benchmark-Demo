package com.example.mask

import android.graphics.Bitmap
import android.graphics.Color
import com.example.benchmark.core.BitmapLifecycleTracker
import com.example.benchmark.core.NativeResourceCounter
import com.example.benchmark.core.RawSegmentationResult
import java.security.MessageDigest
import kotlin.math.max
import kotlin.math.min

data class ProcessedMaskOutcome(
    val width: Int,
    val height: Int,
    val originalMaskBitmap: Bitmap,
    val processedMaskBitmap: Bitmap,
    val binaryMask: BooleanArray,
    val maskAreaRatio: Double,
    val largestComponentRatio: Double,
    val componentCountBeforeFilter: Int,
    val maskSha256: String
)

/**
 * Restores model probability/logit masks to original image space, applies adaptive thresholding,
 * lightweight morphological smoothing, and largest-connected-component filtering around the prompt.
 */
class MaskProcessor {

    fun process(
        raw: RawSegmentationResult,
        targetWidth: Int,
        targetHeight: Int,
        promptXNorm: Float,
        promptYNorm: Float,
        tracker: BitmapLifecycleTracker? = null,
        nativeCounter: NativeResourceCounter? = null
    ): ProcessedMaskOutcome {
        val fullProbs = resizeBilinear(
            src = raw.probabilities,
            srcW = raw.probMaskWidth,
            srcH = raw.probMaskHeight,
            dstW = targetWidth,
            dstH = targetHeight
        )

        val totalPixels = targetWidth * targetHeight
        val origPixels = IntArray(totalPixels)
        var maxProb = 0f
        for (i in 0 until totalPixels) {
            val p = fullProbs[i].coerceIn(0f, 1f)
            if (p > maxProb) maxProb = p
            val gray = (p * 255f + 0.5f).toInt().coerceIn(0, 255)
            origPixels[i] = Color.argb(255, gray, gray, gray)
        }
        val originalMaskBitmap = Bitmap.createBitmap(targetWidth, targetHeight, Bitmap.Config.ARGB_8888)
        originalMaskBitmap.setPixels(origPixels, 0, targetWidth, 0, 0, targetWidth, targetHeight)
        nativeCounter?.tempBitmapsCreated?.incrementAndGet()
        tracker?.record(
            stage = "MASK_PROCESSOR",
            owner = "BenchmarkRunArtifacts",
            bitmap = originalMaskBitmap,
            recycledBefore = false,
            action = "CREATE_ORIGINAL_MASK_BITMAP",
            note = "probMask=${raw.probMaskWidth}x${raw.probMaskHeight} -> ${targetWidth}x${targetHeight}"
        )

        // Adaptive threshold if peak is valid (>=0.25) but slightly below 0.50
        val threshold = when {
            maxProb >= 0.50f -> 0.50f
            maxProb >= 0.25f -> maxProb * 0.6f
            else -> 0.50f
        }

        val rawBinary = BooleanArray(totalPixels) { i -> fullProbs[i] >= threshold }

        // Morphological 3x3 open -> 5x5 close to remove salt noise and bridge small fin gaps
        val opened = morphOpen3x3(rawBinary, targetWidth, targetHeight)
        val closed = morphClose5x5(opened, targetWidth, targetHeight)

        // Connected component selection anchored near prompt point (falling back to largest component)
        val promptX = (promptXNorm * targetWidth).toInt().coerceIn(0, targetWidth - 1)
        val promptY = (promptYNorm * targetHeight).toInt().coerceIn(0, targetHeight - 1)
        val ccResult = keepPrimaryComponent(closed, targetWidth, targetHeight, promptX, promptY)

        var foregroundCount = 0
        val procPixels = IntArray(totalPixels)
        val shaDigest = MessageDigest.getInstance("SHA-256")
        val byteRow = ByteArray(totalPixels)
        for (i in 0 until totalPixels) {
            if (ccResult.filteredMask[i]) {
                procPixels[i] = Color.WHITE
                byteRow[i] = 1
                foregroundCount++
            } else {
                procPixels[i] = Color.BLACK
                byteRow[i] = 0
            }
        }
        shaDigest.update(byteRow)
        val maskSha = shaDigest.digest().joinToString("") { "%02x".format(it) }

        val processedMaskBitmap = Bitmap.createBitmap(targetWidth, targetHeight, Bitmap.Config.ARGB_8888)
        processedMaskBitmap.setPixels(procPixels, 0, targetWidth, 0, 0, targetWidth, targetHeight)
        nativeCounter?.tempBitmapsCreated?.incrementAndGet()
        tracker?.record(
            stage = "MASK_PROCESSOR",
            owner = "BenchmarkRunArtifacts",
            bitmap = processedMaskBitmap,
            recycledBefore = false,
            action = "CREATE_PROCESSED_MASK_BITMAP",
            note = "components=${ccResult.componentCount}, largestRatio=${String.format("%.3f", ccResult.largestComponentRatio)}"
        )

        return ProcessedMaskOutcome(
            width = targetWidth,
            height = targetHeight,
            originalMaskBitmap = originalMaskBitmap,
            processedMaskBitmap = processedMaskBitmap,
            binaryMask = ccResult.filteredMask,
            maskAreaRatio = foregroundCount.toDouble() / totalPixels.coerceAtLeast(1),
            largestComponentRatio = ccResult.largestComponentRatio,
            componentCountBeforeFilter = ccResult.componentCount,
            maskSha256 = maskSha
        )
    }

    private data class ComponentFilterOutcome(
        val filteredMask: BooleanArray,
        val componentCount: Int,
        val largestComponentRatio: Double
    )

    private fun resizeBilinear(
        src: FloatArray,
        srcW: Int,
        srcH: Int,
        dstW: Int,
        dstH: Int
    ): FloatArray {
        if (srcW == dstW && srcH == dstH) return src.copyOf()
        val dst = FloatArray(dstW * dstH)
        val scaleX = srcW.toFloat() / dstW.toFloat()
        val scaleY = srcH.toFloat() / dstH.toFloat()

        for (y in 0 until dstH) {
            val sy = ((y + 0.5f) * scaleY - 0.5f).coerceIn(0f, (srcH - 1).toFloat())
            val y0 = sy.toInt()
            val y1 = min(y0 + 1, srcH - 1)
            val wy = sy - y0
            val row0 = y0 * srcW
            val row1 = y1 * srcW
            val dstRow = y * dstW
            for (x in 0 until dstW) {
                val sx = ((x + 0.5f) * scaleX - 0.5f).coerceIn(0f, (srcW - 1).toFloat())
                val x0 = sx.toInt()
                val x1 = min(x0 + 1, srcW - 1)
                val wx = sx - x0

                val v00 = src[row0 + x0]
                val v10 = src[row0 + x1]
                val v01 = src[row1 + x0]
                val v11 = src[row1 + x1]
                val top = v00 + (v10 - v00) * wx
                val bot = v01 + (v11 - v01) * wx
                dst[dstRow + x] = top + (bot - top) * wy
            }
        }
        return dst
    }

    private fun morphOpen3x3(src: BooleanArray, w: Int, h: Int): BooleanArray {
        val eroded = morphBox(src, w, h, radius = 1, erode = true)
        return morphBox(eroded, w, h, radius = 1, erode = false)
    }

    private fun morphClose5x5(src: BooleanArray, w: Int, h: Int): BooleanArray {
        val dilated = morphBox(src, w, h, radius = 2, erode = false)
        return morphBox(dilated, w, h, radius = 2, erode = true)
    }

    private fun morphBox(src: BooleanArray, w: Int, h: Int, radius: Int, erode: Boolean): BooleanArray {
        val tmp = BooleanArray(w * h)
        val out = BooleanArray(w * h)
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                val xStart = max(0, x - radius)
                val xEnd = min(w - 1, x + radius)
                var res = erode
                for (nx in xStart..xEnd) {
                    val v = src[row + nx]
                    if (erode && !v) {
                        res = false; break
                    } else if (!erode && v) {
                        res = true; break
                    }
                }
                tmp[row + x] = res
            }
        }
        for (y in 0 until h) {
            val yStart = max(0, y - radius)
            val yEnd = min(h - 1, y + radius)
            val row = y * w
            for (x in 0 until w) {
                var res = erode
                for (ny in yStart..yEnd) {
                    val v = tmp[ny * w + x]
                    if (erode && !v) {
                        res = false; break
                    } else if (!erode && v) {
                        res = true; break
                    }
                }
                out[row + x] = res
            }
        }
        return out
    }

    private fun keepPrimaryComponent(
        binary: BooleanArray,
        w: Int,
        h: Int,
        promptX: Int,
        promptY: Int
    ): ComponentFilterOutcome {
        val total = w * h
        val labels = IntArray(total)
        val queue = IntArray(total)
        var currentLabel = 0
        val sizes = mutableListOf(0) // 1-indexed
        val containsPrompt = mutableListOf(false)
        var totalForegroundBeforeFilter = 0
        var maxComponentSize = 0

        for (i in 0 until total) {
            if (!binary[i] || labels[i] != 0) continue
            currentLabel++
            var head = 0
            var tail = 0
            queue[tail++] = i
            labels[i] = currentLabel
            var size = 0
            var hasPrompt = false

            while (head < tail) {
                val idx = queue[head++]
                size++
                val x = idx % w
                val y = idx / w
                if (kotlin.math.abs(x - promptX) <= 12 && kotlin.math.abs(y - promptY) <= 12) {
                    hasPrompt = true
                }
                if (x > 0 && binary[idx - 1] && labels[idx - 1] == 0) {
                    labels[idx - 1] = currentLabel; queue[tail++] = idx - 1
                }
                if (x + 1 < w && binary[idx + 1] && labels[idx + 1] == 0) {
                    labels[idx + 1] = currentLabel; queue[tail++] = idx + 1
                }
                if (y > 0 && binary[idx - w] && labels[idx - w] == 0) {
                    labels[idx - w] = currentLabel; queue[tail++] = idx - w
                }
                if (y + 1 < h && binary[idx + w] && labels[idx + w] == 0) {
                    labels[idx + w] = currentLabel; queue[tail++] = idx + w
                }
            }
            sizes.add(size)
            containsPrompt.add(hasPrompt)
            totalForegroundBeforeFilter += size
            if (size > maxComponentSize) maxComponentSize = size
        }

        if (currentLabel == 0) return ComponentFilterOutcome(BooleanArray(total), 0, 0.0)

        var bestLabel = 1
        var bestScore = -1
        for (lbl in 1..currentLabel) {
            val sz = sizes[lbl]
            val bonus = if (containsPrompt[lbl] && sz > total / 200) sz * 4 else sz
            if (bonus > bestScore) {
                bestScore = bonus
                bestLabel = lbl
            }
        }

        val out = BooleanArray(total) { idx -> labels[idx] == bestLabel }
        val largestRatio = if (totalForegroundBeforeFilter > 0) {
            maxComponentSize.toDouble() / totalForegroundBeforeFilter.toDouble()
        } else 0.0

        return ComponentFilterOutcome(out, currentLabel, largestRatio)
    }
}
