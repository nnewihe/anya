// MatchManifest.kt -- everything about one match that must survive the app
// being killed (MatchManifest.swift's twin, same field names): the recording's
// parts, the court (tapped before recording or after Stop), how far analysis got, and the outputs. Saved as
// manifest.json in the match's folder (MatchStore), atomically, on every change.
package com.build2launch.anyatennis.storage

import kotlinx.serialization.Serializable
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.time.format.FormatStyle
import java.util.UUID

@Serializable
data class MatchManifest(
    val id: String,
    val createdAt: String,                  // ISO-8601 instant
    val state: State,
    val sourceWidth: Int,
    val sourceHeight: Int,
    val sourceFPS: Double,
    val courtCorners: List<Point>? = null,  // analysis px (960x540): near-left, near-right, far-right, far-left; null until tapped
    val band: Band? = null,                 // from the corners
    val calibrationSample: Int? = null,     // the pose sample (source frame) the corners were tapped on
    /**
     * The corners were tapped before recording (Settings): the far pass and the
     * camera track run live from the far proxies, into finish.log. null in
     * matches from builds before 6.
     */
    val liveCourt: Boolean? = null,
    val parts: List<Part> = emptyList(),
    val segments: List<Segment> = emptyList(),
    val samplesAnalysed: Int = 0,           // pose samples in the perception log
    val info: Info = Info(),
    val reel: ReelSummary? = null,
    val savedReelToGallery: Boolean = false,
    val savedRawToGallery: Boolean = false,
    val upload: Upload = Upload(),
    val lastError: String? = null,
    // Premium (Android only; iOS keeps its own): how this match was let through the
    // gate (unlimited | free | grace | unconfigured), null until it has been; and
    // what it is waiting for when it hasn't (signIn | premium | network | verify: an unconfirmed email).
    val premium: String? = null,
    val waiting: String? = null,
) {
    @Serializable
    enum class State {
        calibrated,     // corners tapped before recording, nothing recorded yet
        recording,      // a part is being written (or the app died mid-part)
        paused,         // between parts: interrupted, can resume recording
        needsCourt,     // Stop tapped; waiting for the four corners to be tapped
        finishing,      // court known: the far pass, camera track and reel
        finished,       // reel ready
        failed,         // finishing failed; can be retried
    }

    @Serializable data class Point(val x: Double, val y: Double)

    /** The far band crop, in source pixels (FarBand). */
    @Serializable data class Band(val x1: Int, val y1: Int, val x2: Int, val y2: Int)

    /** One continuous stretch of recording; `firstSourceFrame` is where it starts on the match timeline. */
    @Serializable
    data class Part(val file: String, val firstSourceFrame: Int, val frameCount: Int, val startedAt: String)

    /** One proxy segment: `count` pose samples starting at `firstSourceFrame`. */
    @Serializable
    data class Segment(
        val index: Int, val firstSourceFrame: Int, val count: Int, val nearFile: String,
        val farFile: String? = null,        // court tapped before recording: the far band, cut while recording
    )

    @Serializable
    data class Info(
        val title: String = "",
        val players: List<String> = listOf("", "", "", ""),   // near pair, far pair (singles: first of each)
        val location: String = "",
        val notes: String = "",
    )

    @Serializable
    data class ReelSummary(
        val file: String, val points: Int, val seconds: Double,
        val nearServes: Int, val farServes: Int, val pointEnds: Int,
    )

    @Serializable
    data class Upload(val sessionURL: String? = null, val videoID: String? = null, val privacy: String = "private")

    /** The court is known: the far pass and everything after it can run. */
    val hasCourt: Boolean get() = courtCorners != null && band != null

    /** The court was known from the start, so analysis runs it all while recording. */
    val isLiveCourt: Boolean get() = liveCourt == true && hasCourt

    /** The timeline's length so far, in source frames. */
    val totalFrames: Int get() = parts.lastOrNull()?.let { it.firstSourceFrame + it.frameCount } ?: 0

    val displayTitle: String
        get() = info.title.ifEmpty {
            // "Dec 2, 2026 at 1:55 PM", as iOS's Date.formatted(date: .abbreviated, time: .shortened).
            Instant.parse(createdAt).atZone(ZoneId.systemDefault()).let {
                DateTimeFormatter.ofLocalizedDate(FormatStyle.MEDIUM).format(it) + " at " +
                    DateTimeFormatter.ofLocalizedTime(FormatStyle.SHORT).format(it)
            }
        }

    class Invalid(field: String) : Exception("manifest field $field is not one the app writes")

    /**
     * A manifest is trusted input only after this: a match folder can come back
     * from a backup restore, and its fields name files, build paths and size
     * buffers. Anything outside what the app itself writes is refused.
     */
    fun validated(folderName: String): MatchManifest {
        fun require(ok: Boolean, field: String) { if (!ok) throw Invalid(field) }
        require(runCatching { UUID.fromString(id) }.isSuccess && id == folderName, "id")
        require(runCatching { Instant.parse(createdAt) }.isSuccess, "createdAt")
        require(sourceFPS.isFinite() && sourceFPS > 1 && sourceFPS <= 240, "sourceFPS")
        require(sourceWidth in 16..8192 && sourceHeight in 16..8192, "source size")
        require((courtCorners == null) == (band == null), "court")
        courtCorners?.let { corners ->
            require(corners.size == 4 && corners.all {
                it.x.isFinite() && it.y.isFinite() && it.x in 0.0..960.0 && it.y in 0.0..540.0
            }, "courtCorners")
        }
        band?.let { band ->
            require(band.x1 >= 0 && band.y1 >= 0 && band.x2 <= sourceWidth && band.y2 <= sourceHeight &&
                band.x2 - band.x1 >= minimumBand(sourceWidth) && band.y2 - band.y1 >= minimumBand(sourceHeight, 540), "band")
        }
        require(calibrationSample == null || calibrationSample in 0..100_000_000, "calibrationSample")
        require(parts.all { PART.matches(it.file) && it.firstSourceFrame >= 0 && it.frameCount >= 0 }, "parts")
        require(segments.all {
            NEAR.matches(it.nearFile) && (it.farFile == null || FAR.matches(it.farFile)) && it.firstSourceFrame >= 0 && it.count in 0..1000
        }, "segments")
        require(reel == null || reel!!.file == REEL_FILE, "reel")
        require(upload.videoID == null || VIDEO_ID.matches(upload.videoID!!), "videoID")
        require(upload.sessionURL == null || upload.sessionURL!!.startsWith(YOUTUBE_UPLOAD_PREFIX), "sessionURL")
        require(upload.privacy in listOf("private", "unlisted", "public"), "privacy")
        require(info.players.size == 4, "players")
        require(premium == null || premium in PREMIUM_KINDS, "premium")
        require(waiting == null || waiting in WAITING_FOR, "waiting")
        return this
    }

    companion object {
        const val REEL_FILE = "reel.mp4"
        val PREMIUM_KINDS = setOf("unlimited", "free", "grace", "unconfigured")
        val WAITING_FOR = setOf("signIn", "premium", "network", "verify")
        const val YOUTUBE_UPLOAD_PREFIX = "https://www.googleapis.com/upload/youtube/v3/videos?"
        private val PART = Regex("""^part-\d{3}\.mp4$""")
        private val NEAR = Regex("""^proxies/near-\d{5}\.mp4$""")
        private val FAR = Regex("""^proxies/far-\d{5}\.mp4$""")
        private val VIDEO_ID = Regex("""^[A-Za-z0-9_-]{11}$""")

        /**
         * The smallest far band the app accepts, in source pixels: 8 analysis
         * pixels (32 source pixels at 4K, 16 at 1080p), so the same court is
         * accepted whatever the recording size.
         */
        fun minimumBand(sourceSize: Int, analysisSize: Int = 960): Int = 8 * sourceSize / analysisSize

        fun partFile(number: Int) = "part-%03d.mp4".format(number)
        fun nearFile(index: Int) = "proxies/near-%05d.mp4".format(index)
        fun farFile(index: Int) = "proxies/far-%05d.mp4".format(index)
    }
}
