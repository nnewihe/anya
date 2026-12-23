// MatchController.kt -- one match from the first frame to the reel
// (MatchController.swift's twin). Owns the recorders and the analysis while the
// match is open, keeps the manifest saved at every step, and publishes what the
// screens show.
//
//   create()             a new match: no court yet (court after Stop), or
//                        with the corners tapped on the live preview (court
//                        before recording: everything is analysed live)
//   startRecording()     begin a part (the first, or after an interruption);
//                        the near pose pass runs live (AnalysisScheduler), and
//                        with the court known the far pass and camera track too
//   pauseRecording()     end the part (camera taken, a writer failed)
//   stop()               end the part; the match then needs its court, unless
//                        it has one
//   setCourt(...)        the four corners, tapped on a recorded frame
//   finish()             the far pass + camera track for whatever live analysis
//                        didn't cover (CourtFinisher), the reel
//
// The frame thread only touches the recorders; manifest changes happen on the
// main thread.
package com.build2launch.anyatennis.app

import android.content.Context
import android.media.MediaExtractor
import android.media.MediaFormat
import android.os.SystemClock
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.build2launch.anya2.engine.Court
import com.build2launch.anya2.engine.FarBand
import com.build2launch.anya2.engine.Homography
import com.build2launch.anya2.engine.Point2
import com.build2launch.anya2.perception.BgrImage
import com.build2launch.anya2.perception.CameraRules
import com.build2launch.anya2.perception.NoFeaturesInCalibrationFrame
import com.build2launch.anya2.perception.PerceiveRules
import com.build2launch.anyatennis.BuildConfig
import com.build2launch.anyatennis.analysis.AnalysisScheduler
import com.build2launch.anyatennis.analysis.CourtFinisher
import com.build2launch.anyatennis.capture.CaptureResolution
import com.build2launch.anyatennis.capture.FramePipeline
import com.build2launch.anyatennis.capture.MasterCodec
import com.build2launch.anyatennis.capture.MasterRecorder
import com.build2launch.anyatennis.capture.PartRecorder
import com.build2launch.anyatennis.capture.ProxyRecorder
import com.build2launch.anyatennis.output.ReelExporter
import com.build2launch.anyatennis.storage.CalibrationFrame
import com.build2launch.anyatennis.storage.MatchManifest
import com.build2launch.anyatennis.storage.MatchStore
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.MainScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.time.Instant
import java.util.UUID
import kotlin.math.roundToInt

class MatchController(manifest: MatchManifest, private val context: Context) {
    var manifest by mutableStateOf(manifest)
        private set
    var analysisStatus by mutableStateOf(AnalysisScheduler.Status())
        private set
    /** SystemClock.elapsedRealtime() when the live part began; null when not recording. */
    var recordingSince by mutableStateOf<Long?>(null)
        private set
    var finishingStep by mutableStateOf("")
        internal set
    var finishProgress by mutableStateOf<CourtFinisher.Progress?>(null)
        private set
    var error by mutableStateOf<String?>(null)

    private val main = MainScope()
    private var scheduler: AnalysisScheduler? = null
    private val schedulerOpening = Mutex()
    private var part: PartRecorder? = null
    private var pipeline: FramePipeline? = null
    private var endingPart = false
    /** Called by the watchdog: the part so far is kept, the match pauses. */
    var onRecordingFailed: ((String) -> Unit)? = null

    val isRecording: Boolean get() = recordingSince != null

    /** Seconds recorded across all parts (the live part included). */
    val secondsRecorded: Double
        get() {
            val parts = manifest.parts
            val finished = parts.dropLast(1).sumOf { it.frameCount } / manifest.sourceFPS
            val last = parts.lastOrNull() ?: return 0.0
            val since = recordingSince ?: return finished + last.frameCount / manifest.sourceFPS
            return finished + (SystemClock.elapsedRealtime() - since) / 1000.0
        }

    class SetupError(message: String) : Exception(message)

    // ── recording ─────────────────────────────────────────────────────────

    suspend fun startRecording(pipeline: FramePipeline, cameraClockIsBoottime: Boolean, withAudio: Boolean) {
        if (isRecording || endingPart) return
        val resolution = CaptureResolution.forSource(manifest.sourceWidth, manifest.sourceHeight)
        if (!BuildConfig.DEBUG || !isEmulator()) {
            if (MatchStore.freeBytes() < resolution.minimumFreeBytes) throw SetupError(storageMessage(resolution))
        }
        analysisScheduler()   // restores from the log before new segments arrive
        val m = manifest
        val stride = PerceiveRules.stride(m.sourceFPS).first
        val cameraStep = CameraRules.sampleStep(m.sourceFPS)
        val firstFrame = nextPartStart(m.parts, cameraStep * stride / gcd(cameraStep, stride))
        val file = MatchManifest.partFile(m.parts.size + 1)
        // Court before recording: the far band is cut out as its own proxy stream.
        val band = if (m.isLiveCourt) m.band?.let { b ->
            val far = FarBand(b.x1, b.y1, b.x2, b.y2, 1.0, 1.0)
            ProxyRecorder.BandRect(far.x1, far.y1, far.encodedWidth, far.encodedHeight)
        } else null
        val codec = MasterCodec.choose(m.sourceWidth, m.sourceHeight, m.sourceFPS.roundToInt(), resolution.masterBitRate)
            ?: throw SetupError("This phone has no video encoder that records ${resolution.label}.")
        val part = withContext(Dispatchers.IO) {
            val master = MasterRecorder(MatchStore.file(file, m.id), m.sourceWidth, m.sourceHeight, m.sourceFPS,
                codec, withAudio, cameraClockIsBoottime)
            val proxies = ProxyRecorder(MatchStore.folder(m.id), band,
                m.sourceFPS, stride, firstFrame, (m.segments.maxOfOrNull { it.index } ?: 0) + 1,
            ) { segment -> main.launch { segmentFinished(segment) } }
            PartRecorder(master, proxies, firstFrame) { problem -> main.launch { recordingFailed(problem) } }
        }
        this.part = part
        this.pipeline = pipeline
        update {
            it.copy(parts = it.parts + MatchManifest.Part(file, firstFrame, 0, Instant.now().toString()),
                state = MatchManifest.State.recording)
        }
        recordingSince = SystemClock.elapsedRealtime()
        withContext(Dispatchers.IO) { pipeline.setSink(part) }
    }

    private suspend fun recordingFailed(why: String) {
        pauseRecording()
        error = "Recording stopped: $why. What was recorded before is safe."
        onRecordingFailed?.invoke(why)
    }

    /** End the current part. The match stays open: recording can resume. */
    suspend fun pauseRecording() {
        endPart()
        if (manifest.state == MatchManifest.State.recording) update { it.copy(state = MatchManifest.State.paused) }
    }

    /**
     * Stop for good. A match whose court is known goes on to `finish()`;
     * otherwise it waits for the corners (`needsCourt`).
     */
    suspend fun stop() {
        endPart()
        update { it.copy(state = if (it.hasCourt) MatchManifest.State.finishing else MatchManifest.State.needsCourt) }
        // The near pass catches up meanwhile, so finishing has less to do.
        runCatching { analysisScheduler() }.onSuccess { main.launch { it.drain() } }
    }

    /**
     * The four corners (analysis px: near-left, near-right, far-right, far-left),
     * tapped on `frame` -- the 960x540 analysis frame of pose sample `sample`,
     * decoded from the near proxy. It becomes the camera track's reference, so it
     * must be a frame of this recording.
     */
    fun setCourt(corners: List<Point2>, frame: BgrImage, sample: Int) {
        val withCourt = courtFrom(corners, frame, manifest,
            "Those corners put the far baseline outside the picture. Check the far corners and try again.")
        CourtFinisher.reset(manifest.id)
        // Tapped after Stop now, whatever the match began as: its live analysis (if any) is over.
        if (manifest.liveCourt == true) close()
        update { withCourt(it).copy(calibrationSample = sample, liveCourt = false, state = MatchManifest.State.finishing, lastError = null) }
    }

    /**
     * Everything that needs the court, then the reel (also resumes a finish the
     * app was closed during, or retries a failed one).
     */
    suspend fun finish() {
        if (!manifest.hasCourt) {
            update { it.copy(state = MatchManifest.State.needsCourt) }
            return
        }
        update { it.copy(state = MatchManifest.State.finishing) }
        try {
            finishingStep = "Analysing the last of the recording…"
            val scheduler = analysisScheduler()
            scheduler.finish(manifest.segments, manifest.totalFrames)
            finishingStep = "Finding the far player…"
            val snapshot = manifest
            val finisher = try {
                withContext(Dispatchers.Default) { CourtFinisher(context, snapshot) }
            } catch (failure: NoFeaturesInCalibrationFrame) {
                // The tapped frame can't anchor the camera track: tap again on another.
                val message = "That frame can't anchor the court (too dark or blurred). Pick another frame and tap the corners again."
                update { it.copy(courtCorners = null, band = null, liveCourt = false, state = MatchManifest.State.needsCourt, lastError = message) }
                finishingStep = ""
                error = message
                return
            }
            val result = withContext(Dispatchers.Default) {
                finisher.run { progress -> main.launch { finishProgress = progress } }
            }
            finishProgress = null
            finishingStep = "Cutting the reel…"
            val segments = result.reel.segments.map { Pair(it.start, it.stop) }
            if (segments.isEmpty()) {
                // Not an error to retry: nothing in the recording looked like a point.
                update { it.copy(reel = null, state = MatchManifest.State.finished, lastError = "No points were found in this recording.") }
                finishingStep = ""
                return
            }
            val m = manifest
            if (BuildConfig.DEBUG) Log.i(TAG, "reel segments: " + segments.joinToString { "(%.1f,%.1f)".format(it.first, it.second) })
            val began = System.nanoTime()
            withContext(Dispatchers.IO) { ReelExporter.export(m, segments, MatchStore.file(MatchManifest.REEL_FILE, m.id)) }
            Log.i(TAG, "reel cut in %.1f s".format((System.nanoTime() - began) / 1e9))
            update {
                it.copy(
                    reel = MatchManifest.ReelSummary(MatchManifest.REEL_FILE, segments.size, segments.sumOf { s -> s.second - s.first },
                        result.nearServes.size, result.farServes.size, result.pointEnds.size),
                    state = MatchManifest.State.finished, lastError = null)
            }
            if (!BuildConfig.DEBUG) withContext(Dispatchers.IO) { File(MatchStore.folder(m.id), "proxies").deleteRecursively() }
        } catch (failure: Throwable) {
            Log.e(TAG, "finish failed", failure)
            finishProgress = null
            update { it.copy(state = MatchManifest.State.failed, lastError = failure.message ?: "Making the reel failed.") }
            error = failure.message
        }
        finishingStep = ""
    }

    fun updateInfo(info: MatchManifest.Info) = update { it.copy(info = info) }

    fun update(change: (MatchManifest) -> MatchManifest) {
        manifest = change(manifest)
        save()
    }

    /** Close the analysis (the match is no longer on screen). */
    fun close() {
        scheduler?.close()
        scheduler = null
    }

    // ── internals ─────────────────────────────────────────────────────────

    private suspend fun endPart() {
        // Once only: Stop and an interruption can both arrive while the writers finish.
        if (!isRecording || endingPart) return
        endingPart = true
        try {
            val part = part
            val pipeline = pipeline
            withContext(Dispatchers.IO) {
                pipeline?.setSink(null)    // returns after any frame in flight
                part?.finish()             // every segment handed on before this returns
            }
            val frames = part?.frameCount ?: 0
            update { m -> m.copy(parts = m.parts.dropLast(1) + m.parts.last().copy(frameCount = frames)) }
            this.part = null
            this.pipeline = null
            recordingSince = null
        } finally {
            endingPart = false
        }
    }

    private suspend fun segmentFinished(segment: MatchManifest.Segment) {
        update { m -> m.copy(segments = (m.segments + segment).sortedBy { it.index }) }
        scheduler?.enqueue(segment)
    }

    /** The match's analysis, restored from its log the first time (off the main thread; callers share one restore). */
    private suspend fun analysisScheduler(): AnalysisScheduler = schedulerOpening.withLock {
        scheduler?.let { return it }
        val made = AnalysisScheduler.open(context, manifest)
        scheduler = made
        made.setStatusHandler { status ->
            main.launch {
                analysisStatus = status
                if (manifest.samplesAnalysed != status.samplesAnalysed) {
                    manifest = manifest.copy(samplesAnalysed = status.samplesAnalysed)
                }
            }
        }
        main.launch { made.drain() }
        made
    }

    /** "Less than N GB free…", for the size being recorded. */
    private fun storageMessage(resolution: CaptureResolution): String =
        "Less than ${resolution.minimumFreeBytes / 1_000_000_000} GB free. A match at ${resolution.label} needs about " +
            "${resolution.gigabytesPerHour} GB an hour."

    private fun save() {
        try { MatchStore.save(manifest) } catch (failure: Throwable) { error = "Could not save the match: ${failure.message}" }
    }

    companion object {
        private const val TAG = "AnyaMatch"

        /** A new match. The court is tapped after Stop, on a recorded frame. */
        fun create(context: Context, sourceWidth: Int, sourceHeight: Int, sourceFPS: Double): MatchController {
            val manifest = MatchManifest(
                id = UUID.randomUUID().toString(), createdAt = Instant.now().toString(), state = MatchManifest.State.paused,
                sourceWidth = sourceWidth, sourceHeight = sourceHeight, sourceFPS = sourceFPS)
            MatchStore.create(manifest)
            return MatchController(manifest, context)
        }

        /**
         * A new match whose court was tapped on the live preview before recording
         * (`frame`: the 960x540 analysis frame the corners were tapped on). Its
         * analysis runs it all live, so the reel is ready soon after Stop.
         */
        fun create(corners: List<Point2>, frame: BgrImage, context: Context,
                   sourceWidth: Int, sourceHeight: Int, sourceFPS: Double): MatchController {
            val blank = MatchManifest(
                id = UUID.randomUUID().toString(), createdAt = Instant.now().toString(), state = MatchManifest.State.calibrated,
                sourceWidth = sourceWidth, sourceHeight = sourceHeight, sourceFPS = sourceFPS, liveCourt = true)
            // Checked before the folder exists, so a refused court leaves nothing behind.
            val withCourt = courtFrom(corners, frame, blank,
                "The far baseline isn't in the picture. Aim the camera so the whole court shows.", save = false)
            val manifest = withCourt(blank)
            MatchStore.create(manifest)
            CalibrationFrame.save(frame, manifest.id)
            return MatchController(manifest, context)
        }

        /**
         * The court from four corners (analysis px: near-left, near-right, far-right,
         * far-left) tapped on `frame`, shared by both ways of tapping it: checks the
         * far band, saves the frame (the camera track's reference) unless `save` is
         * false, and returns how to put corners and band into a manifest.
         */
        private fun courtFrom(corners: List<Point2>, frame: BgrImage, manifest: MatchManifest, refused: String,
                          save: Boolean = true): (MatchManifest) -> MatchManifest {
            val band = FarBand.from(Homography.fromCourtCorners(corners), manifest.sourceWidth, manifest.sourceHeight)
            if (bandTooSmall(band)) throw SetupError(refused)
            if (save) CalibrationFrame.save(frame, manifest.id)
            return { m ->
                m.copy(courtCorners = corners.map { c -> MatchManifest.Point(c.x, c.y) },
                    band = MatchManifest.Band(band.x1, band.y1, band.x2, band.y2))
            }
        }

        /**
         * Whether the far band is too small to look for a player in: at most 8
         * analysis pixels across or high (32 source pixels at 4K, as before; 16 at
         * 1080p, so a 1080p recording accepts the same courts as 4K).
         */
        fun bandTooSmall(band: FarBand): Boolean =
            band.width <= MatchManifest.minimumBand((band.scaleX * Court.ANALYSIS_WIDTH).roundToInt()) ||
                band.height <= MatchManifest.minimumBand((band.scaleY * Court.ANALYSIS_HEIGHT).roundToInt(), Court.ANALYSIS_HEIGHT)

        /** Where the next part starts on the timeline: after the previous one, on the grid where pose and camera samples coincide. */
        fun nextPartStart(parts: List<MatchManifest.Part>, grid: Int): Int {
            val last = parts.lastOrNull() ?: return 0
            val end = last.firstSourceFrame + last.frameCount
            return (end + grid - 1) / grid * grid
        }

        /**
         * A match the app died while recording: settle its last part from what is
         * on disk and mark it paused, so it can be resumed or finished.
         */
        fun recoverIfInterrupted(manifest: MatchManifest): MatchManifest {
            var m = manifest
            if (m.state != MatchManifest.State.recording && m.state != MatchManifest.State.finishing) return m
            val last = m.parts.lastOrNull()
            if (m.state == MatchManifest.State.recording && last != null && last.frameCount == 0) {
                val inMaster = countVideoFrames(MatchStore.file(last.file, m.id))
                // A proxy segment can reach past the master's last fragment; the part
                // must cover both, or the next part would overlap analysed frames.
                val stride = PerceiveRules.stride(m.sourceFPS).first
                val inProxies = m.segments.filter { it.firstSourceFrame >= last.firstSourceFrame }
                    .maxOfOrNull { it.firstSourceFrame + it.count * stride - last.firstSourceFrame } ?: 0
                m = m.copy(parts = m.parts.dropLast(1) + last.copy(frameCount = maxOf(inMaster, inProxies)),
                    state = MatchManifest.State.paused)
            } else if (m.state == MatchManifest.State.recording) {
                m = m.copy(state = MatchManifest.State.paused)
            } else {
                m = m.copy(state = MatchManifest.State.failed,
                    lastError = "The app closed while the reel was being made. Tap Finish to carry on from where it stopped.")
            }
            // Proxy files of a segment that never finished are unreadable; drop them.
            val known = m.segments.flatMap { listOfNotNull(it.nearFile, it.farFile) }.toSet()
            File(MatchStore.folder(m.id), "proxies").listFiles()?.forEach { file ->
                if ("proxies/${file.name}" !in known) file.delete()
            }
            MatchStore.save(m)
            return m
        }

        /** Video samples in a (possibly cut-short) fragmented master. */
        private fun countVideoFrames(file: File): Int {
            if (!file.exists() || file.length() == 0L) return 0
            val extractor = MediaExtractor()
            return try {
                extractor.setDataSource(file.path)
                val track = (0 until extractor.trackCount).firstOrNull {
                    extractor.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true
                } ?: return 0
                extractor.selectTrack(track)
                var count = 0
                while (extractor.sampleTime >= 0) { count += 1; extractor.advance() }
                count
            } catch (failure: Throwable) {
                0
            } finally {
                extractor.release()
            }
        }

        private fun gcd(a: Int, b: Int): Int = if (b == 0) a else gcd(b, a % b)

        private fun isEmulator() = android.os.Build.FINGERPRINT.contains("generic") || android.os.Build.HARDWARE.contains("ranchu")
    }
}
