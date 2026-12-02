package com.example.turkishphotosearch

import com.example.turkishphotosearch.ml.ClipImagePreprocessor
import com.example.turkishphotosearch.ml.CropRect
import org.junit.Assert.assertEquals
import org.junit.Test

class ClipImagePreprocessorTest {

    @Test
    fun yatayVeDikeyGorsellerIcinMerkezKirpmaDogruHesaplanmali() {
        val landscape = ClipImagePreprocessor.calculateCenterCrop(width = 1920, height = 1080)
        assertEquals(CropRect(left = 420, top = 0, size = 1080), landscape)

        val portrait = ClipImagePreprocessor.calculateCenterCrop(width = 1080, height = 1920)
        assertEquals(CropRect(left = 0, top = 420, size = 1080), portrait)
    }

    @Test
    fun argbPikselleriNchwDuzenindeVeClipNormalizasyonuIleCevrilmeli() {
        val redPixel = 0xFFFF0000.toInt()
        val bluePixel = 0xFF0000FF.toInt()
        val pixels = intArrayOf(redPixel, bluePixel)

        val tensor = ClipImagePreprocessor.argbPixelsToNchwTensor(
            pixels = pixels,
            width = 2,
            height = 1
        )

        assertEquals(6, tensor.size)

        val eps = 0.0001f
        assertEquals((1.0f - ClipImagePreprocessor.MEAN[0]) / ClipImagePreprocessor.STD[0], tensor[0], eps)
        assertEquals((0.0f - ClipImagePreprocessor.MEAN[0]) / ClipImagePreprocessor.STD[0], tensor[1], eps)

        assertEquals((0.0f - ClipImagePreprocessor.MEAN[1]) / ClipImagePreprocessor.STD[1], tensor[2], eps)
        assertEquals((0.0f - ClipImagePreprocessor.MEAN[1]) / ClipImagePreprocessor.STD[1], tensor[3], eps)

        assertEquals((0.0f - ClipImagePreprocessor.MEAN[2]) / ClipImagePreprocessor.STD[2], tensor[4], eps)
        assertEquals((1.0f - ClipImagePreprocessor.MEAN[2]) / ClipImagePreprocessor.STD[2], tensor[5], eps)
    }

    @Test
    fun standart224GorselIcinTensorBoyutu150528Olmali() {
        val pixels = IntArray(224 * 224) { 0xFF000000.toInt() }
        val tensor = ClipImagePreprocessor.argbPixelsToNchwTensor(pixels)

        assertEquals(150_528, tensor.size)
    }
}