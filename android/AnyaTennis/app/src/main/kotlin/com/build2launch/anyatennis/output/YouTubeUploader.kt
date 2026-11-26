// YouTubeUploader.kt -- uploads a reel to the user's own YouTube channel
// (YouTubeUploader.swift's twin). Hidden while BuildConfig.YOUTUBE_CLIENT_CONFIGURED
// is false: Google identifies an Android app by its package name and signing
// SHA-1, so it works only once an Android OAuth client exists for the Play
// app-signing key (PLAY_STORE.md, "YouTube").
//
//   sign-in      Google Identity AuthorizationClient, scope youtube.upload only
//   session      POST .../upload/youtube/v3/videos?uploadType=resumable -> Location
//   upload       UploadWorker (WorkManager): PUT the file in 8 MB chunks; after a
//                failure it asks the session how much arrived and carries on
// The session URL is saved in the manifest, so an upload survives the app
// being closed. Nothing else is ever sent to Google.
package com.build2launch.anyatennis.output

import android.app.Activity
import android.content.Context
import androidx.work.BackoffPolicy
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import com.build2launch.anyatennis.BuildConfig
import com.build2launch.anyatennis.storage.MatchManifest
import com.build2launch.anyatennis.storage.MatchStore
import com.google.android.gms.auth.api.identity.AuthorizationRequest
import com.google.android.gms.auth.api.identity.AuthorizationResult
import com.google.android.gms.auth.api.identity.Identity
import com.google.android.gms.common.api.Scope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.tasks.await
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonObject
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.TimeUnit

object YouTubeUploader {
    val isConfigured: Boolean get() = BuildConfig.YOUTUBE_CLIENT_CONFIGURED
    private const val SCOPE = "https://www.googleapis.com/auth/youtube.upload"
    private const val CHUNK = 8 * 1024 * 1024

    class NeedsConsent(val result: AuthorizationResult) : Exception("Google needs your permission to upload.")

    /** An access token for youtube.upload, or NeedsConsent with the screen to show. */
    suspend fun accessToken(context: Context): String {
        val request = AuthorizationRequest.builder().setRequestedScopes(listOf(Scope(SCOPE))).build()
        val result = Identity.getAuthorizationClient(context).authorize(request).await()
        if (result.hasResolution()) throw NeedsConsent(result)
        return result.accessToken ?: throw IOException("Google gave no access token.")
    }

    /** The token from the consent screen's result intent. */
    fun tokenFromConsent(activity: Activity, data: android.content.Intent?): String =
        Identity.getAuthorizationClient(activity).getAuthorizationResultFromIntent(data).accessToken
            ?: throw IOException("Google gave no access token.")

    /** Open a resumable upload session; returns its URL. */
    suspend fun openSession(file: File, title: String, description: String, privacy: String, token: String): String =
        withContext(Dispatchers.IO) {
            val body = buildJsonObject {
                putJsonObject("snippet") {
                    put("title", title.take(100)); put("description", description.take(5000)); put("categoryId", "17")
                }
                putJsonObject("status") { put("privacyStatus", privacy); put("selfDeclaredMadeForKids", false) }
            }.toString().toByteArray()
            val connection = URL("https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status")
                .openConnection() as HttpURLConnection
            try {
                connection.requestMethod = "POST"
                connection.doOutput = true
                connection.setRequestProperty("Authorization", "Bearer $token")
                connection.setRequestProperty("Content-Type", "application/json; charset=UTF-8")
                connection.setRequestProperty("X-Upload-Content-Type", "video/mp4")
                connection.setRequestProperty("X-Upload-Content-Length", file.length().toString())
                connection.outputStream.use { it.write(body) }
                if (connection.responseCode !in 200..299) throw IOException("YouTube refused the upload (${connection.responseCode}).")
                val location = connection.getHeaderField("Location") ?: throw IOException("YouTube gave no upload address.")
                if (!location.startsWith(MatchManifest.YOUTUBE_UPLOAD_PREFIX)) throw IOException("Unexpected upload address.")
                location
            } finally {
                connection.disconnect()
            }
        }

    /** Send (or resume sending) the reel in the background. */
    fun send(context: Context, matchID: String) {
        val request = OneTimeWorkRequestBuilder<UploadWorker>()
            .setInputData(workDataOf("match" to matchID))
            .setConstraints(Constraints.Builder().setRequiredNetworkType(NetworkType.CONNECTED).build())
            .setBackoffCriteria(BackoffPolicy.EXPONENTIAL, 30, TimeUnit.SECONDS)
            .build()
        WorkManager.getInstance(context).enqueueUniqueWork("upload-$matchID", ExistingWorkPolicy.KEEP, request)
    }

    suspend fun signOut(context: Context) {
        runCatching { Identity.getSignInClient(context).signOut().await() }
    }

    /** One chunked PUT pass from wherever the session has got to. Returns the video ID when complete. */
    internal fun upload(file: File, session: String, token: String): String? {
        val total = file.length()
        var offset = committed(session, token, total) ?: return null
        RandomAccessFile(file, "r").use { input ->
            val chunk = ByteArray(CHUNK)
            while (offset < total) {
                val length = minOf(CHUNK.toLong(), total - offset).toInt()
                input.seek(offset); input.readFully(chunk, 0, length)
                val connection = URL(session).openConnection() as HttpURLConnection
                try {
                    connection.requestMethod = "PUT"
                    connection.doOutput = true
                    connection.setFixedLengthStreamingMode(length)
                    connection.setRequestProperty("Authorization", "Bearer $token")
                    connection.setRequestProperty("Content-Range", "bytes $offset-${offset + length - 1}/$total")
                    connection.outputStream.use { it.write(chunk, 0, length) }
                    when (val code = connection.responseCode) {
                        200, 201 -> return videoID(connection)
                        308 -> offset = rangeEnd(connection) ?: offset
                        else -> throw IOException("YouTube upload failed ($code).")
                    }
                } finally {
                    connection.disconnect()
                }
            }
        }
        return null
    }

    /** Bytes the session already holds; null if the upload is in fact complete (and then nothing to do). */
    private fun committed(session: String, token: String, total: Long): Long? {
        val connection = URL(session).openConnection() as HttpURLConnection
        try {
            connection.requestMethod = "PUT"
            connection.doOutput = true
            connection.setFixedLengthStreamingMode(0)
            connection.setRequestProperty("Authorization", "Bearer $token")
            connection.setRequestProperty("Content-Range", "bytes */$total")
            connection.outputStream.close()
            return when (val code = connection.responseCode) {
                308 -> rangeEnd(connection) ?: 0L
                200, 201 -> null
                else -> throw IOException("YouTube upload session failed ($code).")
            }
        } finally {
            connection.disconnect()
        }
    }

    private fun rangeEnd(connection: HttpURLConnection): Long? =
        connection.getHeaderField("Range")?.substringAfter('-')?.toLongOrNull()?.plus(1)

    private fun videoID(connection: HttpURLConnection): String? {
        val text = connection.inputStream.bufferedReader().use { it.readText() }
        return Regex("\"id\"\\s*:\\s*\"([A-Za-z0-9_-]{11})\"").find(text)?.groupValues?.get(1)
    }
}

/** The upload, run by WorkManager so it survives the app closing. */
class UploadWorker(context: Context, parameters: WorkerParameters) : CoroutineWorker(context, parameters) {
    override suspend fun doWork(): Result {
        val matchID = inputData.getString("match") ?: return Result.failure()
        val manifest = runCatching { MatchStore.also { it.init(applicationContext) }.load(matchID) }.getOrNull()
            ?: return Result.failure()
        val session = manifest.upload.sessionURL ?: return Result.failure()
        val reel = manifest.reel ?: return Result.failure()
        return try {
            val token = YouTubeUploader.accessToken(applicationContext)
            val videoID = withContext(Dispatchers.IO) {
                YouTubeUploader.upload(MatchStore.file(reel.file, matchID), session, token)
            }
            val latest = MatchStore.load(matchID)
            MatchStore.save(latest.copy(upload = latest.upload.copy(videoID = videoID, sessionURL = if (videoID != null) null else session),
                lastError = null))
            Result.success()
        } catch (needsConsent: YouTubeUploader.NeedsConsent) {
            saveError(matchID, "Open the match and tap Upload again to let Google continue.")
            Result.failure()
        } catch (error: Throwable) {
            if (runAttemptCount < 5) Result.retry() else { saveError(matchID, error.message ?: "YouTube upload failed."); Result.failure() }
        }
    }

    private fun saveError(matchID: String, message: String) {
        runCatching { MatchStore.load(matchID).let { MatchStore.save(it.copy(lastError = message)) } }
    }
}
