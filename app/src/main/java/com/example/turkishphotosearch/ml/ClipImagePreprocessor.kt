package com.example.turkishphotosearch.ml

data class CropRect(
    val left: Int,
    val top: Int,
    val size: Int
)

object ClipImagePreprocessor {

    const val IMAGE_SIZE = 224

    val MEAN = floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f)
    val STD = floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f)

    fun calculateCenterCrop(width: Int, height: Int): CropRect {
        require(width > 0 && height > 0) {
            "Görsel boyutları pozitif olmalıdır: ${width}x${height}"
        }
        val size = minOf(width, height)
        val left = (width - size) / 2
        val top = (height - size) / 2
        return CropRect(left = left, top = top, size = size)
    }

    fun argbPixelsToNchwTensor(
        pixels: IntArray,
        width: Int = IMAGE_SIZE,
        height: Int = IMAGE_SIZE
    ): FloatArray {
        val channelSize = width * height
        require(pixels.size == channelSize) {
            "Piksel dizisi boyutu uyuşmuyor: beklenen=$channelSize, gelen=${pixels.size}"
        }

        val tensor = FloatArray(3 * channelSize)

        for (i in 0 until channelSize) {
            val pixel = pixels[i]
            val r = ((pixel shr 16) and 0xFF) / 255.0f
            val g = ((pixel shr 8) and 0xFF) / 255.0f
            val b = (pixel and 0xFF) / 255.0f

            tensor[i] = (r - MEAN[0]) / STD[0]
            tensor[channelSize + i] = (g - MEAN[1]) / STD[1]
            tensor[2 * channelSize + i] = (b - MEAN[2]) / STD[2]
        }

        return tensor
    }
}