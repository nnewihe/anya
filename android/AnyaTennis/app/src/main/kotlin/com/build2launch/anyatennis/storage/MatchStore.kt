// MatchStore.kt -- one folder per match under the app's private files (MatchStore.swift's twin):
//   manifest.json          MatchManifest
//   calibration.gray/.png  the 960x540 frame the corners were tapped on
//   part-001.mp4 ...       master recording, one file per part
//   proxies/near-00001.mp4, far-00001.mp4 ...   2 s proxy segments
//   perception.log         PerceptionLog (what analysis has done so far)
//   reel.mp4               the highlight reel
// Private app storage, not shared storage: these are the app's working files,
// and the user exports what they want to the Gallery or through Share. Matches
// are excluded from cloud backup (res/xml/backup_rules.xml): ~15 GB an hour.
package com.build2launch.anyatennis.storage

import android.content.Context
import android.os.StatFs
import kotlinx.serialization.json.Json
import java.io.File
import java.util.UUID

object MatchStore {
    private lateinit var base: File
    private val json = Json { prettyPrint = true; ignoreUnknownKeys = true; encodeDefaults = true }

    fun init(context: Context) {
        base = File(context.filesDir, "Matches").apply { mkdirs() }
    }

    val root: File get() = base

    fun folder(id: String): File {
        // Only ever a UUID (MatchManifest.validated): never "..", never a path.
        require(runCatching { UUID.fromString(id) }.isSuccess && UUID.fromString(id).toString() == id.lowercase()) {
            "match id must be a UUID"
        }
        return File(base, id)
    }

    fun file(name: String, id: String): File {
        val folder = folder(id).canonicalFile
        val file = File(folder, name).canonicalFile
        require(file.path.startsWith(folder.path + File.separator)) { "file outside its match folder" }
        return file
    }

    fun create(manifest: MatchManifest) {
        File(folder(manifest.id), "proxies").mkdirs()
        save(manifest)
    }

    /** Atomic: a kill mid-write leaves the previous manifest intact. */
    @Synchronized
    fun save(manifest: MatchManifest) {
        val target = file("manifest.json", manifest.id)
        val temporary = File(target.parentFile, "manifest.json.tmp")
        temporary.outputStream().use { out ->
            out.write(json.encodeToString(MatchManifest.serializer(), manifest).toByteArray())
            out.fd.sync()
        }
        if (!temporary.renameTo(target)) throw java.io.IOException("could not save the match")
    }

    /** The match in folder `id`, refused unless every field is one the app could have written. */
    fun load(id: String): MatchManifest {
        val text = file("manifest.json", id).readText()
        return json.decodeFromString(MatchManifest.serializer(), text).validated(id)
    }

    /** Every match, newest first. Folders without a readable manifest are skipped. */
    fun all(): List<MatchManifest> =
        (base.list() ?: emptyArray()).mapNotNull { id ->
            // A manifest that won't load drops out of My matches: say so in the log.
            runCatching { load(id) }.onFailure { android.util.Log.w("AnyaStore", "match $id won't load", it) }.getOrNull()
        }
            .sortedByDescending { it.createdAt }

    fun delete(id: String) {
        folder(id).deleteRecursively()
    }

    /** Bytes free on the volume holding the matches. */
    fun freeBytes(): Long = runCatching { StatFs(base.path).availableBytes }.getOrDefault(0L)
}
