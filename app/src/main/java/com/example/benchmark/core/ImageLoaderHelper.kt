package com.example.benchmark.core

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import android.os.SystemClock
import android.provider.OpenableColumns
import androidx.exifinterface.media.ExifInterface
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.ByteArrayInputStream
import java.security.MessageDigest
import kotlin.math.max
import kotlin.math.roundToInt

class ImageLoaderHelper(private val context: Context) {

    suspend fun loadFromUri(uri: Uri, maxLongEdge: Int = 1600): LoadedImageInput =
        withContext(Dispatchers.IO) {
            val tStart = SystemClock.elapsedRealtimeNanos()
            val bytes = context.contentResolver.openInputStream(uri)?.use { it.readBytes() }
                ?: error("无法读取选中图片内容")

            val sha256 = sha256Hex(bytes)
            val displayName = queryDisplayName(uri) ?: "photo_${sha256.take(8)}.jpg"
            val bitmap = decodeOrientedScaled(bytes, maxLongEdge)
            val elapsedMs = (SystemClock.elapsedRealtimeNanos() - tStart) / 1_000_000.0

            LoadedImageInput(
                displayName = displayName,
                sourceUriString = uri.toString(),
                bitmap = bitmap,
                sha256 = sha256,
                width = bitmap.width,
                height = bitmap.height,
                decodeDurationMs = elapsedMs
            )
        }

    suspend fun loadFromDrawableRes(resId: Int, label: String, maxLongEdge: Int = 1600): LoadedImageInput =
        withContext(Dispatchers.IO) {
            val tStart = SystemClock.elapsedRealtimeNanos()
            val rawBitmap = BitmapFactory.decodeResource(context.resources, resId)
                ?: error("无法加载内置示例图: $label")
            val bitmap = scaleIfNeeded(rawBitmap, maxLongEdge)
            if (bitmap != rawBitmap) rawBitmap.recycle()

            val baos = java.io.ByteArrayOutputStream()
            bitmap.compress(Bitmap.CompressFormat.JPEG, 92, baos)
            val sha256 = sha256Hex(baos.toByteArray())
            val elapsedMs = (SystemClock.elapsedRealtimeNanos() - tStart) / 1_000_000.0

            LoadedImageInput(
                displayName = label,
                sourceUriString = "drawable://$label",
                bitmap = bitmap,
                sha256 = sha256,
                width = bitmap.width,
                height = bitmap.height,
                decodeDurationMs = elapsedMs
            )
        }

    private fun decodeOrientedScaled(bytes: ByteArray, maxLongEdge: Int): Bitmap {
        val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, boundsOpts)
        val rawW = boundsOpts.outWidth.coerceAtLeast(1)
        val rawH = boundsOpts.outHeight.coerceAtLeast(1)

        var sampleSize = 1
        while (max(rawW / sampleSize, rawH / sampleSize) > maxLongEdge * 2) {
            sampleSize *= 2
        }

        val decodeOpts = BitmapFactory.Options().apply {
            inSampleSize = sampleSize
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decoded = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, decodeOpts)
            ?: error("图片解码失败")

        val exifOrientation = try {
            ExifInterface(ByteArrayInputStream(bytes)).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
        } catch (_: Throwable) {
            ExifInterface.ORIENTATION_NORMAL
        }

        val oriented = applyExifOrientation(decoded, exifOrientation)
        if (oriented != decoded) decoded.recycle()
        val finalBmp = scaleIfNeeded(oriented, maxLongEdge)
        if (finalBmp != oriented) oriented.recycle()
        return finalBmp
    }

    private fun applyExifOrientation(bitmap: Bitmap, orientation: Int): Bitmap {
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.postRotate(90f)
                matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.postRotate(270f)
                matrix.postScale(-1f, 1f)
            }
            else -> return bitmap
        }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }

    private fun scaleIfNeeded(bitmap: Bitmap, maxLongEdge: Int): Bitmap {
        val longEdge = max(bitmap.width, bitmap.height)
        if (longEdge <= maxLongEdge) return bitmap
        val scale = maxLongEdge.toFloat() / longEdge.toFloat()
        val nw = (bitmap.width * scale).roundToInt().coerceAtLeast(1)
        val nh = (bitmap.height * scale).roundToInt().coerceAtLeast(1)
        return Bitmap.createScaledBitmap(bitmap, nw, nh, true)
    }

    private fun queryDisplayName(uri: Uri): String? {
        return try {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
                ?.use { cursor ->
                    if (cursor.moveToFirst()) cursor.getString(0) else null
                }
        } catch (_: Throwable) {
            null
        }
    }

    private fun sha256Hex(bytes: ByteArray): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
        return digest.joinToString("") { "%02x".format(it) }
    }
}
