package com.example.turkishphotosearch.ml

import android.content.Context
import java.io.File

class AssetModelStorage(private val context: Context) {

    private val modelsDir: File
        get() = File(context.filesDir, "models").apply {
            if (!exists()) mkdirs()
        }

    fun ensureModelFile(assetName: String): File {
        val targetFile = File(modelsDir, assetName)
        val expectedLength = readAssetLengthOrNull(assetName)

        if (targetFile.exists() && expectedLength != null && targetFile.length() == expectedLength) {
            return targetFile
        }

        val tempFile = File(modelsDir, "$assetName.tmp")
        if (tempFile.exists()) tempFile.delete()

        context.assets.open(assetName).use { input ->
            tempFile.outputStream().buffered(BUFFER_SIZE).use { output ->
                input.copyTo(output, BUFFER_SIZE)
            }
        }

        if (targetFile.exists()) targetFile.delete()
        check(tempFile.renameTo(targetFile)) {
            "Model dosyasi tasinamadi: ${tempFile.absolutePath} -> ${targetFile.absolutePath}"
        }
        return targetFile
    }

    private fun readAssetLengthOrNull(assetName: String): Long? = try {
        context.assets.openFd(assetName).use { it.length }
    } catch (_: Exception) {
        null
    }

    companion object {
        private const val BUFFER_SIZE = 64 * 1024
    }
}