// AnalysisScheduler.kt -- runs anya2 on the match while it is being recorded, a
// segment at a time (AnalysisScheduler.swift's twin):
//
//   proxy segment (2 s) -> decode -> pose on near + far (Perceiver)
//     -> camera track on every 3rd sample -> LiveMatchAnalysis
//     -> perception.log (so a restart resumes here)
//
// It runs behind the camera by however long a segment takes to analyse, and
// catches up when it can. Recording always wins: when the phone gets hot
// (thermal status SEVERE or worse) analysis pauses between segments and the
// backlog drains after Stop.
//
// Invariant: every sample handed to LiveMatchAnalysis is in the log, in order,
// with no holes -- each is logged right after it is added. So a restore
// (replaying the log) is exactly where the live run had got to.
//
// Everything here runs on its own single thread, as the Swift actor does,
// with two helpers so a sample's work overlaps instead of queueing:
//   anya.decode     decodes the proxies a few samples ahead
//   anya.pose.far   runs the far pass while this thread runs the near pass
// (the GPU runs one model at a time, but each pass's CPU half -- letterbox,
// input conversion, decode -- overlaps the other's GPU half). Results are the
// same as running everything in order: each pass owns its model and buffers.
package com.build2launch.anyatennis.analysis

import android.content.Context
import android.os.PowerManager
import android.util.Log
import com.build2launch.anya2.engine.BatchResult
import com.build2launch.anya2.engine.Court
import com.build2launch.anya2.engine.FarBand
import com.build2launch.anya2.engine.Homography
import com.build2launch.anya2.engine.Point2
import com.build2launch.anya2.engine.WalkingModel
import com.build2launch.anya2.perception.BgrImage
import com.build2launch.anya2.perception.CameraReference
import com.build2launch.anya2.perception.CameraRules
import com.build2launch.anya2.perception.CameraSample
import com.build2launch.anya2.perception.LetterboxGeometry
import com.build2launch.anya2.perception.LiveCameraTrack
import com.build2launch.anya2.perception.LiveMatchAnalysis
import com.build2launch.anya2.perception.LoggedSample
import com.build2launch.anya2.perception.PassRow
import com.build2launch.anya2.perception.PerceiveRules
import com.build2launch.anya2.perception.PerceivedSample
import com.build2launch.anya2.perception.Perceiver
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
        val farPlayers: Int = 0,
        val pausedForHeat: Boolean = false,
        val compute: String = "",
    )

    val matchID = manifest.id
    private val sourceFPS = manifest.sourceFPS
    private val poseFPS = PerceiveRules.stride(sourceFPS).second
    private val analysis: LiveMatchAnalysis
    private val perceiver: Perceiver
    private val runners: List<LitePoseRunner>
    private val log = PerceptionLog(MatchStore.file("perception.log", manifest.id))
    private val scope = CoroutineScope(SupervisorJob() + dispatcher)
    private val queue = ArrayList<MatchManifest.Segment>()       // sorted by index, no repeats
    private val queuedIndices = HashSet<Int>()
    private var running = false
    private var ignoreHeat = false                               // set at Stop
    private var status = Status()
    private var onStatus: ((Status) -> Unit)? = null
    private val empty = PerceivedSample(PassRow(), PassRow())
    private val decoder = Executors.newSingleThreadExecutor { Thread(it, "anya.decode") }
    private val farPass = Executors.newSingleThreadExecutor { Thread(it, "anya.pose.far") }

    init {
        val corners = manifest.courtCorners.map { Point2(it.x, it.y) }
        val reference = CameraReference(CalibrationFrame.load(manifest.id), corners, NativeOpenCv)
        val camera = LiveCameraTrack(reference, corners, CameraRules.sampleStep(sourceFPS), NativeOpenCv::leastSquaresHomography)
        analysis = LiveMatchAnalysis(camera, Homography.fromCourtCorners(corners), sourceFPS, WalkingModel.bundled())
        val band = FarBand(manifest.band.x1, manifest.band.y1, manifest.band.x2, manifest.band.y2,
            manifest.sourceWidth.toDouble() / Court.ANALYSIS_WIDTH, manifest.sourceHeight.toDouble() / Court.ANALYSIS_HEIGHT)
        val nearGeometry = LetterboxGeometry(Court.ANALYSIS_WIDTH, Court.ANALYSIS_HEIGHT, PerceiveRules.NEAR_IMGSZ)
        val farGeometry = LetterboxGeometry(band.encodedWidth, band.encodedHeight, PerceiveRules.FAR_IMGSZ)
        val near: LitePoseRunner
        val far: LitePoseRunner
        try {
            near = LitePoseRunner.create(context, nearGeometry.inputWidth, nearGeometry.inputHeight)
            // Created, run and closed on its own thread (a GPU delegate may be tied to one).
            far = try {
                onFarThread { LitePoseRunner.create(context, farGeometry.inputWidth, farGeometry.inputHeight) }
            } catch (error: Throwable) { near.close(); throw error }
        } catch (error: Throwable) {
            decoder.shutdown(); farPass.shutdown()
            throw error
        }
        runners = listOf(near, far)
        perceiver = Perceiver(near, far, band)
        Log.i(TAG, "pose: near ${near.width}x${near.height} on ${near.hardware}, far ${far.width}x${far.height} on ${far.hardware}")

        // Replay. Entries are in order by construction; anything else (a hole,
        // a duplicate) is bridged with nobody-seen samples or skipped.
        log.readEach { entry ->
            val expected = analysis.expectedSourceFrame
            if (entry.sourceFrame < expected || (entry.sourceFrame - expected) % analysis.poseStride != 0) return@readEach
            while (analysis.expectedSourceFrame < entry.sourceFrame) {
                val frame = analysis.expectedSourceFrame
                analysis.replay(empty, frame, if (analysis.camera.isSampleFrame(frame)) CameraSample.Failed else CameraSample.None)
            }
            analysis.replay(entry.perceived, entry.sourceFrame, entry.camera)
        }
        status = Status(compute = "near ${near.hardware}, far ${far.hardware}")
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

    /** Queue `segment` unless it is queued already or the log covers it, keeping timeline order. */
    private fun insert(segment: MatchManifest.Segment) {
        if (segment.index in queuedIndices) return
        if (segment.firstSourceFrame + segment.count * analysis.poseStride <= analysis.expectedSourceFrame) return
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
                    runCatching { fillGap(segment.firstSourceFrame + segment.count * analysis.poseStride) }
                }
                queue.removeAt(0)
                queuedIndices -= segment.index
                publish()
            }
        } finally {
            running = false
        }
    }

    /** The whole match's result, once every recorded segment is analysed. */
    suspend fun finish(segments: List<MatchManifest.Segment>): BatchResult = withContext(dispatcher) {
        ignoreHeat = true
        for (segment in segments) insert(segment)
        while (running || queue.isNotEmpty()) {
            if (!running) drain() else delay(100)
        }
        analysis.finish()
    }

    // ── one segment ───────────────────────────────────────────────────────

    private fun analyse(segment: MatchManifest.Segment) {
        fillGap(segment.firstSourceFrame)
        val clock = StageClock()
        val frames = SegmentFrames(segment, MatchStore.folder(matchID))
        var nearPeople = status.nearPlayers
        var farPeople = status.farPlayers
        try {
            while (true) {
                val sample = clock.time(0) { frames.next() } ?: break
                val sourceFrame = segment.firstSourceFrame + sample.index * analysis.poseStride
                if (sourceFrame < analysis.expectedSourceFrame) continue   // already in the log
                val n = sample.near
                val f = sample.far
                val perceived = clock.time(1) { if (n != null && f != null) perceive(n, f) else empty }
                val camera = clock.time(2) {
                    val cameraFrame = if (n != null && analysis.camera.isSampleFrame(sourceFrame)) grayscale(n) else null
                    analysis.add(perceived, sourceFrame, cameraFrame)
                }
                clock.time(3) { log.append(listOf(LoggedSample(sourceFrame, camera, perceived)), sync = false) }
                nearPeople = perceived.near.people
                farPeople = perceived.far.people
            }
        } finally {
            frames.close()
        }
        status = status.copy(nearPlayers = nearPeople, farPlayers = farPeople)
        if (BuildConfig.DEBUG) Log.i(TAG, "segment ${segment.index}: ${clock.report(segment.count)}")
        // A segment cut short (kill mid-write) leaves its tail samples empty.
        fillGap(segment.firstSourceFrame + segment.count * analysis.poseStride)
        log.append(emptyList(), sync = true)
    }

    /** Both passes at once: far on its thread, near on this one. */
    private fun perceive(near: BgrImage, far: BgrImage): PerceivedSample {
        val farRow = farPass.submit(Callable { perceiver.far(far) })
        val nearRow = try { perceiver.near(near) } finally { runCatching { farRow.get() } }
        return PerceivedSample(nearRow, unwrap { farRow.get() })
    }

    private fun <T> onFarThread(block: () -> T): T = unwrap { farPass.submit(Callable { block() }).get() }

    private inline fun <T> unwrap(block: () -> T): T =
        try { block() } catch (error: ExecutionException) { throw error.cause ?: error }

    /** A segment's frames per sample (either may be missing), decoded ahead on anya.decode. */
    private class Sample(val index: Int, val near: BgrImage?, val far: BgrImage?)

    private inner class SegmentFrames(segment: MatchManifest.Segment, folder: File) : Closeable {
        private val ready = ArrayBlockingQueue<Any>(DECODE_AHEAD)     // Sample, then DONE or the Throwable
        private val cancelled = AtomicBoolean(false)
        private var ended = false

        init {
            decoder.execute {
                val last: Any = try {
                    ProxySegmentReader(File(folder, segment.nearFile), poseFPS).use { near ->
                        ProxySegmentReader(File(folder, segment.farFile), poseFPS).use { far ->
                            var nearFrame = near.next()
                            var farFrame = far.next()
                            for (i in 0 until segment.count) {
                                if (cancelled.get()) break
                                // Frames are matched to samples by timestamp, so a frame the
                                // encoder dropped leaves one sample empty instead of shifting
                                // every later one.
                                while (nearFrame != null && nearFrame.first < i) nearFrame = near.next()
                                while (farFrame != null && farFrame.first < i) farFrame = far.next()
                                ready.put(Sample(i, nearFrame?.takeIf { it.first == i }?.second, farFrame?.takeIf { it.first == i }?.second))
                            }
                        }
                    }
                    DONE
                } catch (error: Throwable) {
                    error
                }
                ready.put(last)
            }
        }

        /** The next sample's frames, or null after the last. Throws what the decoder threw. */
        fun next(): Sample? {
            if (ended) return null
            val item = ready.take()
            if (item is Sample) return item
            ended = true
            if (item is Throwable) throw item
            return null
        }

        /** Stop the decoder and wait for it to let go of the files. */
        override fun close() {
            cancelled.set(true)
            while (!ended) {
                val item = ready.take()
                if (item !is Sample) ended = true
            }
        }
    }

    /** Nobody-seen samples for timeline frames no segment covers, each logged as added. */
    private fun fillGap(upTo: Int) {
        while (analysis.expectedSourceFrame < upTo) {
            val frame = analysis.expectedSourceFrame
            val camera = analysis.add(empty, frame, null)
            log.append(listOf(LoggedSample(frame, camera, empty)), sync = false)
        }
    }

    private fun isHot(): Boolean =
        context.getSystemService(PowerManager::class.java).currentThermalStatus >= PowerManager.THERMAL_STATUS_SEVERE

    private fun updateCounts() {
        status = status.copy(
            samplesAnalysed = analysis.expectedSourceFrame / analysis.poseStride,
            secondsAnalysed = analysis.expectedSourceFrame / sourceFPS,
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
            runners[0].close()
            runCatching { onFarThread { runners[1].close() } }
            decoder.shutdown(); farPass.shutdown()
        }.invokeOnCompletion { dispatcher.close() }
    }

    /** Debug timing of one segment's stages: decode, pose, camera + anya2, log. */
    private class StageClock {
        private val nanos = LongArray(4)
        inline fun <T> time(stage: Int, block: () -> T): T {
            val start = System.nanoTime()
            try { return block() } finally { nanos[stage] += System.nanoTime() - start }
        }
        fun report(samples: Int): String {
            val names = listOf("waiting for frames", "pose", "camera+anya2", "log")
            return names.indices.joinToString { "${names[it]} %.0f ms".format(nanos[it] / 1e6 / samples) } + " per sample"
        }
    }

    companion object {
        private const val TAG = "AnyaAnalysis"
        private const val DECODE_AHEAD = 4
        private val DONE = Any()

        /** Restore from the perception log (cheap: no pose is re-run) or start fresh, on the analysis thread. */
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
