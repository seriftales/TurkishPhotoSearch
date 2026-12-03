package com.example.turkishphotosearch.ml

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build


object BitmapImageLoader {

    const val CLIP_INPUT_SIZE = 224

    fun load224x224ArgbPixels(context: Context, uri: Uri): IntArray {
        val decoded = decodeDownsampledSoftwareBitmap(context, uri)
            ?: error("Gorsel okunamadi: $uri")
        return try {
            bitmapTo224x224Argb(decoded)
        } finally {
            if (!decoded.isRecycled) decoded.recycle()
        }
    }

    fun bitmapTo224x224Argb(source: Bitmap): IntArray {
        val side = minOf(source.width, source.height)
        val left = (source.width - side) / 2
        val top = (source.height - side) / 2

        val cropped = if (source.width == source.height) {
            source
        } else {
            Bitmap.createBitmap(source, left, top, side, side)
        }

        val scaled = if (cropped.width == CLIP_INPUT_SIZE && cropped.height == CLIP_INPUT_SIZE) {
            cropped
        } else {
            Bitmap.createScaledBitmap(cropped, CLIP_INPUT_SIZE, CLIP_INPUT_SIZE, true)
        }

        return try {
            val pixels = IntArray(CLIP_INPUT_SIZE * CLIP_INPUT_SIZE)
            scaled.getPixels(pixels, 0, CLIP_INPUT_SIZE, 0, 0, CLIP_INPUT_SIZE, CLIP_INPUT_SIZE)
            pixels
        } finally {
            if (scaled !== cropped && !scaled.isRecycled) scaled.recycle()
            if (cropped !== source && !cropped.isRecycled) cropped.recycle()
        }
    }

    private fun decodeDownsampledSoftwareBitmap(context: Context, uri: Uri): Bitmap? {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val source = ImageDecoder.createSource(context.contentResolver, uri)
            ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                // HARDWARE bitmap getPixels() sirasinda coker; SOFTWARE zorunlu
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                decoder.isMutableRequired = false

                val minSide = minOf(info.size.width, info.size.height)
                if (minSide > CLIP_INPUT_SIZE * 2) {
                    val scale = CLIP_INPUT_SIZE.toFloat() / minSide.toFloat()
                    val targetW = maxOf(CLIP_INPUT_SIZE, (info.size.width * scale).toInt())
                    val targetH = maxOf(CLIP_INPUT_SIZE, (info.size.height * scale).toInt())
                    decoder.setTargetSize(targetW, targetH)
                }
            }
        } else {
            decodeLegacy(context, uri)
        }
    }

    private fun decodeLegacy(context: Context, uri: Uri): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, bounds)
        }
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null

        var sampleSize = 1
        val minSide = minOf(bounds.outWidth, bounds.outHeight)
        while (minSide / (sampleSize * 2) >= CLIP_INPUT_SIZE) {
            sampleSize *= 2
        }

        val decodeOpts = BitmapFactory.Options().apply {
            inSampleSize = sampleSize
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        return context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, decodeOpts)
        }
    }
}