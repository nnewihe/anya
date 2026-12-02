// AnalysisScheduler.kt -- the part of analysis that runs while recording
// (AnalysisScheduler.swift's twin), a segment at a time. Two modes, fixed per
// match by its manifest:
//
// Court after Stop (near only):
//   proxy segment (2 s) -> decode -> near pose (NearPass) -> perception.log
// It needs no court, so it runs from the first frame; everything that needs the
// court (the far pass, the camera track, stages 5-8) runs after Stop in
// CourtFinisher, once the corners are tapped.
//
// Court before recording (manifest.isLiveCourt): everything, live:
//   near + far proxy segment -> decode -> near pose -> perception.log
//                                      -> far pose (FarPass) + camera track
//                                         (LiveMatchAnalysis.add) -> finish.log
// finish.log is written exactly as CourtFinisher writes it (far people + the
// camera registration, near empty), so DeferredLog, a resume after a kill and
// CourtFinisher.run work unchanged: at Stop the finisher replays both logs and
// finds nothing left to decode.
//
// It runs behind the camera by
// however long a segment takes, and catches up when it can. Recording always
// wins: when the phone gets hot (thermal status SEVERE or worse) it pauses
// between segments and the backlog drains after Stop.
//
// Invariant: perception.log (and, live, finish.log) holds one entry per pose
// sample, in order, with no holes (gaps between parts are logged as nobody
// seen), so after a kill it resumes where it got to, and the finisher can walk
// it sample by sample. A sample's near entry is written before its finish
// entry, so finish.log is never ahead of perception.log.
//
// Everything here runs on its own single thread, as the Swift actor does, with
// anya.decode decoding the proxies a few samples ahead and, live, anya.pose.far
// running the far pass while this thread runs the near pass.
package com.build2launch.anyatennis.analysis

import android.content.Context
import android.os.PowerManager
import android.util.Log
import com.build2launch.anya2.engine.Court
import com.build2launch.anya2.engine.FarBand
import com.build2launch.anya2.engine.Homography
import com.build2launch.anya2.engine.Point2
import com.build2launch.anya2.engine.WalkingModel
import com.build2launch.anya2.perception.BgrImage
import com.build2launch.anya2.perception.CameraReference
import com.build2launch.anya2.perception.CameraRules
import com.build2launch.anya2.perception.DeferredLog
import com.build2launch.anya2.perception.FarPass
import com.build2launch.anya2.perception.LetterboxGeometry
import com.build2launch.anya2.perception.CameraSample
import com.build2launch.anya2.perception.LiveCameraTrack
import com.build2launch.anya2.perception.LiveMatchAnalysis
import com.build2launch.anya2.perception.LoggedSample
import com.build2launch.anya2.perception.NearPass
import com.build2launch.anya2.perception.PassRow
import com.build2launch.anya2.perception.PerceiveRules
import com.build2launch.anya2.perception.PerceivedSample
import com.build2launch.anya2.perception.PerceptionLog
import com.build2launch.anya2.perception.grayscale
import com.build2launch.anyatennis.BuildConfig
import com.build2launch.anyatennis.storage.CalibrationFrame
import com.build2launch.anyatennis.storage.MatchManifest
import com.build2launch.anyatennis.storage.MatchStore
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.ExecutorCoroutineDispatcher
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.Closeable
import java.io.File
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class AnalysisScheduler private constructor(
    private val context: Context,
    manifest: MatchManifest,
    private val dispatcher: ExecutorCoroutineDispatcher,
) : Closeable {
    data class Status(
        val samplesAnalysed: Int = 0,
        val secondsAnalysed: Double = 0.0,
        val segmentsWaiting: Int = 0,
        val nearPlayers: Int = 0,
        val farPlayers: Int? = null,          // null unless the court is known (live)
        val pausedForHeat: Boolean = false,
        val compute: String = "",
    )

    val matchID = manifest.id
    private val sourceFPS = manifest.sourceFPS
    private val poseStride = PerceiveRules.stride(sourceFPS).first
    private val poseFPS = PerceiveRules.stride(sourceFPS).second
    private val runner: LitePoseRunner
    private val nearPass: NearPass
    private val log = PerceptionLog(MatchStore.file("perception.log", manifest.id))
    /** The court-known half (court tapped before recording), or null. */
    private val live: Live?
    private val scope = CoroutineScope(SupervisorJob() + dispatcher)
    private var nextSourceFrame = 0                              // the next pose sample the log needs
    private val queue = ArrayList<MatchManifest.Segment>()       // sorted by index, no repeats
    private val queuedIndices = HashSet<Int>()
    private var running = false
    private var ignoreHeat = false                               // set at Stop
    private var status = Status()
    private var onStatus: ((Status) -> Unit)? = null
    private val empty = PerceivedSample(PassRow(), PassRow())
    private val decoder = Executors.newSingleThreadExecutor { Thread(it, "anya.decode") }

    /**
     * Everything that needs the court, run live: the far pass on its own thread
     * and model, the camera track + stages 5-8, and finish.log.
     */
    private class Live(
        val analysis: LiveMatchAnalysis,
        val farPass: FarPass,
        val farRunner: LitePoseRunner,
        val farThread: ExecutorService,
        val finishLog: PerceptionLog,
    )

    init {
        // Entries are in order by construction; the next sample is after the last.
        var last = -1
        log.readEach { last = maxOf(last, it.sourceFrame) }
        nextSourceFrame = if (last < 0) 0 else last + poseStride
        val geometry = LetterboxGeometry(Court.ANALYSIS_WIDTH, Court.ANALYSIS_HEIGHT, PerceiveRules.NEAR_IMGSZ)
        runner = try {
            LitePoseRunner.create(context, geometry.inputWidth, geometry.inputHeight)
        } catch (error: Throwable) {
            decoder.shutdown()
            throw error
        }
        nearPass = NearPass(runner)
        live = try {
            if (manifest.isLiveCourt) openLive(manifest) else null
        } catch (error: Throwable) {
            runner.close(); decoder.shutdown()
            throw error
        }
        Log.i(TAG, "pose: near ${runner.width}x${runner.height} on ${runner.hardware}" +
            (live?.let { ", far ${it.farRunner.width}x${it.farRunner.height} on ${it.farRunner.hardware}" } ?: ""))
        status = Status(compute = "near ${runner.hardware}" + (live?.let { ", far ${it.farRunner.hardware}" } ?: ""),
            farPlayers = if (live != null) 0 else null)
        for (segment in manifest.segments) insert(segment)
        updateCounts()
    }

    fun setStatusHandler(handler: (Status) -> Unit) = scope.launch {
        onStatus = handler
        handler(status)
    }

    /** A new segment is on disk. */
    fun enqueue(segment: MatchManifest.Segment) = scope.launch {
        insert(segment)
        publish()
        if (!running) drain()
    }

    /** The court-known half: replay what both logs hold, so it resumes where it got to. */
    private fun openLive(manifest: MatchManifest): Live {
        val corners = manifest.courtCorners!!.map { Point2(it.x, it.y) }
        val b = manifest.band!!
        val band = FarBand(b.x1, b.y1, b.x2, b.y2,
            manifest.sourceWidth.toDouble() / Court.ANALYSIS_WIDTH, manifest.sourceHeight.toDouble() / Court.ANALYSIS_HEIGHT)
        // Throws NoFeaturesInCalibrationFrame when the tapped frame can't anchor the camera track.
        val reference = CameraReference(CalibrationFrame.load(manifest.id), corners, NativeOpenCv)
        val camera = LiveCameraTrack(reference, corners, CameraRules.sampleStep(sourceFPS), NativeOpenCv::leastSquaresHomography)
        val analysis = LiveMatchAnalysis(camera, Homography.fromCourtCorners(corners), sourceFPS, WalkingModel.bundled())
        val finishLog = PerceptionLog(MatchStore.file(CourtFinisher.FINISH_LOG, manifest.id))
        DeferredLog.readEach(log, finishLog) { analysis.replay(it.perceived, it.sourceFrame, it.camera) }
        val farGeometry = LetterboxGeometry(band.encodedWidth, band.encodedHeight, PerceiveRules.FAR_IMGSZ)
        val farThread = Executors.newSingleThreadExecutor { Thread(it, "anya.pose.far") }
        // Created, run and closed on its own thread (a GPU delegate may be tied to one).
        val farRunner = try {
            unwrap { farThread.submit(Callable { LitePoseRunner.create(context, farGeometry.inputWidth, farGeometry.inputHeight) }).get() }
        } catch (error: Throwable) {
            farThread.shutdown()
            throw error
        }
        return Live(analysis, FarPass(farRunner, band), farRunner, farThread, finishLog)
    }

    /** The next pose sample some log still needs (live, finish.log may be a sample behind perception.log). */
    private val expectedSourceFrame: Int
        get() = live?.let { minOf(nextSourceFrame, it.analysis.expectedSourceFrame) } ?: nextSourceFrame

    /** Queue `segment` unless it is queued already or the logs cover it, keeping timeline order. */
    private fun insert(segment: MatchManifest.Segment) {
        if (segment.index in queuedIndices) return
        if (segment.firstSourceFrame + segment.count * poseStride <= expectedSourceFrame) return
        queuedIndices += segment.index
        val at = queue.indexOfFirst { it.index > segment.index }.let { if (it < 0) queue.size else it }
        queue.add(at, segment)
    }

    /** Analyse everything queued (one loop at a time). */
    suspend fun drain(): Unit = withContext(dispatcher) {
        if (running) return@withContext
        running = true
        try {
            while (queue.isNotEmpty()) {
                val segment = queue.first()
                if (!ignoreHeat && isHot()) {
                    status = status.copy(pausedForHeat = true)
                    publish()
                    delay(5000)
                    continue
                }
                status = status.copy(pausedForHeat = false)
                try {
                    analyse(segment)
                } catch (error: Throwable) {
                    // An unreadable segment (cut short by a kill) or a pose failure
                    // counts as nobody seen: the timeline must not stall.
                    Log.w(TAG, "segment ${segment.index} unreadable", error)
                    runCatching { fillGap(segment.firstSourceFrame + segment.count * poseStride) }
                }
                queue.removeAt(0)
                queuedIndices -= segment.index
                publish()
            }
        } finally {
            running = false
        }
    }

    /**
     * Every recorded segment analysed (Stop): the near log is complete up to the
     * end of the recording. `totalFrames`: the timeline's end.
     */
    suspend fun finish(segments: List<MatchManifest.Segment>, totalFrames: Int): Unit = withContext(dispatcher) {
        ignoreHeat = true
        for (segment in segments) insert(segment)
        while (running || queue.isNotEmpty()) {
            if (!running) drain() else delay(100)
        }
        fillGap(totalFrames)
        log.append(emptyList(), sync = true)
        live?.finishLog?.append(emptyList(), sync = true)
    }

    // ── one segment ───────────────────────────────────────────────────────

    private fun analyse(segment: MatchManifest.Segment) {
        fillGap(segment.firstSourceFrame)
        val clock = StageClock()
        val frames = SegmentFrames(segment, MatchStore.folder(matchID), withFar = live != null && segment.farFile != null)
        var nearPeople = status.nearPlayers
        var farPeople = status.farPlayers
        try {
            while (true) {
                val sample = clock.time(0) { frames.next() } ?: break
                val sourceFrame = segment.firstSourceFrame + sample.index * poseStride
                if (sourceFrame < expectedSourceFrame) continue   // already in the logs
                val n = sample.near
                val f = sample.far
                val (nearRow, farRow) = clock.time(1) { perceive(n, f) }
                clock.time(2) {
                    // Near first, so finish.log is never ahead of perception.log.
                    if (sourceFrame >= nextSourceFrame) {
                        log.append(listOf(LoggedSample(sourceFrame, CameraSample.None, PerceivedSample(nearRow, PassRow()))), sync = false)
                        nextSourceFrame = sourceFrame + poseStride
                    }
                    live?.let { court ->
                        val cameraFrame = if (n != null && court.analysis.camera.isSampleFrame(sourceFrame)) grayscale(n) else null
                        val camera = court.analysis.add(PerceivedSample(nearRow, farRow), sourceFrame, cameraFrame)
                        court.finishLog.append(listOf(LoggedSample(sourceFrame, camera, PerceivedSample(PassRow(), farRow))), sync = false)
                    }
                }
                nearPeople = nearRow.people
                if (live != null) farPeople = farRow.people
            }
        } finally {
            frames.close()
        }
        status = status.copy(nearPlayers = nearPeople, farPlayers = farPeople)
        if (BuildConfig.DEBUG) Log.i(TAG, "segment ${segment.index}: ${clock.report(segment.count)}")
        // A segment cut short (kill mid-write) leaves its tail samples empty.
        fillGap(segment.firstSourceFrame + segment.count * poseStride)
        log.append(emptyList(), sync = true)
        live?.finishLog?.append(emptyList(), sync = true)
    }

    /** The near pass here and, live, the far pass on its own thread at the same time. */
    private fun perceive(near: BgrImage?, far: BgrImage?): Pair<PassRow, PassRow> {
        val court = live
        if (court == null || far == null) return Pair(if (near != null) nearPass.people(near) else PassRow(), PassRow())
        val farRow = court.farThread.submit(Callable { court.farPass.people(far) })
        val nearRow = try { if (near != null) nearPass.people(near) else PassRow() } finally { runCatching { farRow.get() } }
        return Pair(nearRow, unwrap { farRow.get() })
    }

    private inline fun <T> unwrap(block: () -> T): T =
        try { block() } catch (error: ExecutionException) { throw error.cause ?: error }

    /** A segment's frames per sample (either may be missing), decoded ahead on anya.decode. */
    private class Sample(val index: Int, val near: BgrImage?, val far: BgrImage?)

    private inner class SegmentFrames(segment: MatchManifest.Segment, folder: File, withFar: Boolean) : Closeable {
        private val ready = ArrayBlockingQueue<Any>(DECODE_AHEAD)     // Sample, then DONE or the Throwable
        private val cancelled = AtomicBoolean(false)
        private var ended = false

        init {
            decoder.execute {
                val last: Any = try {
                    ProxySegmentReader(File(folder, segment.nearFile), poseFPS).use { near ->
                        // An unreadable far file leaves the far people empty, not the near ones.
                        val far = if (withFar) runCatching { ProxySegmentReader(File(folder, segment.farFile!!), poseFPS) }
                            .onFailure { Log.w(TAG, "far segment ${segment.index} unreadable", it) }.getOrNull() else null
                        try {
                            var nearFrame = near.next()
                            var farFrame = far?.next()
                            for (i in 0 until segment.count) {
                                if (cancelled.get()) break
                                // Frames are matched to samples by timestamp, so a frame the
                                // encoder dropped leaves one sample empty instead of shifting
                                // every later one.
                                while (nearFrame != null && nearFrame.first < i) nearFrame = near.next()
                                while (farFrame != null && farFrame.first < i) farFrame = far?.next()
                                ready.put(Sample(i, nearFrame?.takeIf { it.first == i }?.second, farFrame?.takeIf { it.first == i }?.second))
                            }
                        } finally {
                            far?.close()
                        }
                    }
                    DONE
                } catch (error: Throwable) {
                    error
                }
                ready.put(last)
            }
        }

        /** The next sample's frame, or null after the last. Throws what the decoder threw. */
        fun next(): Sample? {
            if (ended) return null
            val item = ready.take()
            if (item is Sample) return item
            ended = true
            if (item is Throwable) throw item
            return null
        }

        /** Stop the decoder and wait for it to let go of the file. */
        override fun close() {
            cancelled.set(true)
            while (!ended) {
                val item = ready.take()
                if (item !is Sample) ended = true
            }
        }
    }

    /** Nobody-seen samples for timeline frames no segment covers (a seam between parts, a lost segment). */
    private fun fillGap(upTo: Int) {
        while (expectedSourceFrame < upTo) {
            val frame = expectedSourceFrame
            if (frame >= nextSourceFrame) {
                log.append(listOf(LoggedSample(frame, CameraSample.None, empty)), sync = false)
                nextSourceFrame = frame + poseStride
            }
            live?.let { court ->
                if (court.analysis.expectedSourceFrame == frame) {
                    val camera = court.analysis.add(empty, frame, null)   // a camera sample with no frame fails
                    court.finishLog.append(listOf(LoggedSample(frame, camera, empty)), sync = false)
                }
            }
        }
    }

    private fun isHot(): Boolean =
        context.getSystemService(PowerManager::class.java).currentThermalStatus >= PowerManager.THERMAL_STATUS_SEVERE

    private fun updateCounts() {
        status = status.copy(
            samplesAnalysed = expectedSourceFrame / poseStride,
            secondsAnalysed = expectedSourceFrame / sourceFPS,
            segmentsWaiting = queue.size,
        )
    }

    private fun publish() {
        updateCounts()
        onStatus?.invoke(status)
    }

    override fun close() {
        scope.launch {
            log.close()
            runner.close()
            live?.let { court ->
                court.finishLog.close()
                runCatching { unwrap { court.farThread.submit(Callable { court.farRunner.close() }).get() } }
                court.farThread.shutdown()
            }
            decoder.shutdown()
        }.invokeOnCompletion { dispatcher.close() }
    }

    /** Debug timing of one segment's stages: decode, pose, camera + logs. */
    private class StageClock {
        private val nanos = LongArray(3)
        inline fun <T> time(stage: Int, block: () -> T): T {
            val start = System.nanoTime()
            try { return block() } finally { nanos[stage] += System.nanoTime() - start }
        }
        fun report(samples: Int): String {
            val names = listOf("waiting for frames", "pose", "camera+logs")
            return names.indices.joinToString { "${names[it]} %.0f ms".format(nanos[it] / 1e6 / samples) } + " per sample"
        }
    }

    companion object {
        private const val TAG = "AnyaAnalysis"
        private const val DECODE_AHEAD = 4
        private val DONE = Any()

        /** Resume from the perception log or start fresh, on the analysis thread. */
        suspend fun open(context: Context, manifest: MatchManifest): AnalysisScheduler {
            val dispatcher = Executors.newSingleThreadExecutor { Thread(it, "anya.analysis") }.asCoroutineDispatcher()
            return try {
                withContext(dispatcher) { AnalysisScheduler(context.applicationContext, manifest, dispatcher) }
            } catch (error: Throwable) {
                dispatcher.close()
                throw error
            }
        }
    }
}
