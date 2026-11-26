// GallerySaver.kt -- copies videos into the phone's Gallery (PhotosSaver.swift's
// twin): Movies/Anya Tennis through MediaStore, so no storage permission is
// needed (scoped storage, Android 10+).
package com.build2launch.anyatennis.output

import android.content.ContentValues
import android.content.Context
import android.os.Environment
import android.provider.MediaStore
import java.io.File
import java.io.IOException

object GallerySaver {
    fun save(context: Context, videos: List<File>, names: List<String>) {
        val resolver = context.contentResolver
        val collection = MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        for ((file, name) in videos.zip(names)) {
            val values = ContentValues().apply {
                put(MediaStore.Video.Media.DISPLAY_NAME, name)
                put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/Anya Tennis")
                put(MediaStore.Video.Media.IS_PENDING, 1)
            }
            val uri = resolver.insert(collection, values) ?: throw IOException("The Gallery refused the video.")
            try {
                resolver.openOutputStream(uri)?.use { out -> file.inputStream().use { it.copyTo(out, 1 shl 20) } }
                    ?: throw IOException("The Gallery refused the video.")
                resolver.update(uri, ContentValues().apply { put(MediaStore.Video.Media.IS_PENDING, 0) }, null, null)
            } catch (error: Throwable) {
                resolver.delete(uri, null, null)
                throw error
            }
        }
    }
}
