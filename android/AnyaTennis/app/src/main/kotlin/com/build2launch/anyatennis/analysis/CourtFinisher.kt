// CourtFinisher.kt -- after Stop, once the four corners are tapped (CourtFinisher.swift's
// twin): everything that needs the court, for every pose sample of the match,
// then the anya2 result.
//
//   anya.master    the 4K master, decoded in order; the far band cropped out of
//                  every pose-sample frame as BT.601 BGR      (video decoder)
//   anya.register  the near proxy's camera-sample frames, registered against the
//                  tapped frame in order (SampleRegistrar)     (CPU, OpenCV)
//   caller         per sample, in order: the near people from perception.log, the
//                  far pass (FarPass), the warp -> LiveMatchAnalysis, finish.log
//                                                              (GPU / CPU)
//
// The three use different hardware, so they overlap: the wait after the taps is
// about the slowest of the three, not their sum.
//
// Resumable: finish.log holds the far people + warp of every sample done, so
// after a kill DeferredLog replays perception.log + finish.log into the analysis
// in seconds and the loop carries on from the next sample.
package com.build2launch.anyatennis.analysis

import android.content.Context
import android.graphics.ImageFormat
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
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
import com.build2launch.anya2.perception.DeferredLog
import com.build2launch.anya2.perception.FarPass
import com.build2launch.anya2.perception.LetterboxGeometry
import com.build2launch.anya2.perception.LiveCameraTrack
import com.build2launch.anya2.perception.LiveMatchAnalysis
import com.build2launch.anya2.perception.LoggedSample
import com.build2launch.anya2.perception.PassRow
import com.build2launch.anya2.perception.PerceiveRules
import com.build2launch.anya2.perception.PerceivedSample
import com.build2launch.anya2.perception.PerceptionLog
import com.build2launch.anya2.perception.Region
import com.build2launch.anya2.perception.SampleRegistrar
import com.build2launch.anya2.perception.SwscaleBt601
import com.build2launch.anya2.perception.YuvPlanes
import com.build2launch.anya2.perception.grayscale
import com.build2launch.anyatennis.storage.CalibrationFrame
import com.build2launch.anyatennis.storage.MatchManifest
import com.build2launch.anyatennis.storage.MatchStore
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

class CourtFinisher(private val context: Context, private val manifest: MatchManifest) {
    data class Progress(
        val samplesDone: Int = 0,
        val samplesTotal: Int = 0,
        val pausedForHeat: Boolean = false,
        val secondsLeft: Double? = null,
    )

    class NoCourt : Exception("The court hasn't been tapped yet.")

    private val corners: List<Point2>
    private val band: FarBand
    private val reference: CameraReference
    private val analysis: LiveMatchAnalysis
    private val nearLog = PerceptionLog(MatchStore.file("perception.log", manifest.id))
    private val finishLog = PerceptionLog(MatchStore.file(FINISH_LOG, manifest.id))
    private val poseStride: Int
    private val cancelled = AtomicBoolean(false)

    init {
        val tapped = manifest.courtCorners ?: throw NoCourt()
        val b = manifest.band ?: throw NoCourt()
        corners = tapped.map { Point2(it.x, it.y) }
        band = FarBand(b.x1, b.y1, b.x2, b.y2,
            manifest.sourceWidth.toDouble() / Court.ANALYSIS_WIDTH, manifest.sourceHeight.toDouble() / Court.ANALYSIS_HEIGHT)
        // Throws NoFeaturesInCalibrationFrame when the tapped frame can't anchor the camera track.
        reference = CameraReference(CalibrationFrame.load(manifest.id), corners, NativeOpenCv)
        val camera = LiveCameraTrack(reference, corners, CameraRules.sampleStep(manifest.sourceFPS), NativeOpenCv::leastSquaresHomography)
        analysis = LiveMatchAnalysis(camera, Homography.fromCourtCorners(corners), manifest.sourceFPS, WalkingModel.bundled())
        poseStride = analysis.poseStride
        DeferredLog.readEach(nearLog, finishLog) { analysis.replay(it.perceived, it.sourceFrame, it.camera) }
    }

    fun cancel() = cancelled.set(true)

    /** Run the rest of the match (blocking: call off the main thread) and return anya2's result. */
    fun run(progress: (Progress) -> Unit): BatchResult {
        val start = analysis.expectedSourceFrame
        var total = 0
        nearLog.readEach { total += 1 }
        var status = Progress(samplesDone = start / poseStride, samplesTotal = total)
        progress(status)

        // Created, run and closed on this thread (a GPU delegate may be tied to one).
        val farGeometry = LetterboxGeometry(band.encodedWidth, band.encodedHeight, PerceiveRules.FAR_IMGSZ)
        val runner = LitePoseRunner.create(context, farGeometry.inputWidth, farGeometry.inputHeight)
        Log.i(TAG, "far pass ${runner.width}x${runner.height} on ${runner.hardware}; resuming at frame $start of $total samples")
        val farPass = FarPass(runner, band)
        val crop = farPass.alignedCrop
        val farFrames = Producer<Pair<Int, BgrImage>>("anya.master", 12) { emit ->
            MasterBandReader.read(manifest, crop.first, poseStride, start, cancelled, emit)
        }
        val warps = Producer<Pair<Int, Homography?>>("anya.register", 64) { emit ->
            registerCameraSamples(SampleRegistrar(reference), start, emit)
        }
        try {
            var nextFar = farFrames.take()
            var nextWarp = warps.take()
            val entries = nearLog.reader()
            val began = System.nanoTime()
            var doneHere = 0
            while (entries.hasNext()) {
                val entry = entries.next()
                if (entry.sourceFrame < start) continue
                if (cancelled.get()) throw InterruptedException("finishing was cancelled")
                val frame = entry.sourceFrame
                // The far people: the band of this sample's master frame, if there is one.
                while (nextFar != null && nextFar.first < frame) nextFar = farFrames.take()
                val far = nextFar
                val farRow = if (far != null && far.first == frame) farPass.people(far.second, crop.second) else PassRow()
                // The camera: registered on anya.register (failed = CameraSample.Failed).
                val camera = if (!analysis.camera.isSampleFrame(frame)) CameraSample.None else {
                    while (nextWarp != null && nextWarp.first < frame) nextWarp = warps.take()
                    val warp = nextWarp?.takeIf { it.first == frame }?.second
                    if (warp != null) CameraSample.Registered(warp) else CameraSample.Failed
                }
                analysis.replay(PerceivedSample(entry.perceived.near, farRow), frame, camera)
                doneHere += 1
                finishLog.append(listOf(LoggedSample(frame, camera, PerceivedSample(PassRow(), farRow))), sync = doneHere % 30 == 0)
                status = status.copy(samplesDone = status.samplesDone + 1)
                if (doneHere % 15 == 0) {
                    val rate = doneHere / ((System.nanoTime() - began) / 1e9)
                    status = status.copy(secondsLeft = if (rate > 0) (status.samplesTotal - status.samplesDone) / rate else null,
                        pausedForHeat = false)
                    // The phone first: rest while it is hot, as live analysis does.
                    while (isHot() && !cancelled.get()) {
                        status = status.copy(pausedForHeat = true)
                        progress(status)
                        Thread.sleep(5000)
                    }
                    progress(status)
                }
            }
            finishLog.append(emptyList(), sync = true)
        } finally {
            cancelled.set(true)
            farFrames.close()
            warps.close()
            finishLog.close()
            runner.close()
        }
        progress(status.copy(samplesDone = status.samplesTotal, secondsLeft = 0.0))
        return analysis.finish()
    }

    /** anya.register: every camera-sample frame from `start` on, registered in order. */
    private fun registerCameraSamples(registrar: SampleRegistrar, start: Int, emit: (Pair<Int, Homography?>) -> Unit) {
        val folder = MatchStore.folder(manifest.id)
        val step = CameraRules.sampleStep(manifest.sourceFPS)
        val poseFPS = PerceiveRules.stride(manifest.sourceFPS).second
        for (segment in manifest.segments.sortedBy { it.index }) {
            if (cancelled.get()) return
            if (segment.firstSourceFrame + segment.count * poseStride <= start) continue
            val reader = try { ProxySegmentReader(File(folder, segment.nearFile), poseFPS) } catch (error: IOException) { continue }
            reader.use {
                while (!cancelled.get()) {
                    val (index, pixels) = it.next() ?: break
                    val frame = segment.firstSourceFrame + index * poseStride
                    if (index >= segment.count || frame < start || frame % step != 0) continue
                    emit(Pair(frame, registrar.register(grayscale(pixels))))
                }
            }
        }
    }

    private fun isHot(): Boolean =
        context.getSystemService(PowerManager::class.java).currentThermalStatus >= PowerManager.THERMAL_STATUS_SEVERE

    /** One producer thread feeding a bounded queue, in order; take() is null after the last item. */
    private class Producer<T : Any>(name: String, capacity: Int, body: ((T) -> Unit) -> Unit) : Closeable {
        private val queue = ArrayBlockingQueue<Any>(capacity)
        private val stop = AtomicBoolean(false)
        private var ended = false
        private val thread = Thread({
            val last: Any = try {
                body { item -> while (!stop.get() && !queue.offer(item, 50, java.util.concurrent.TimeUnit.MILLISECONDS)) {} }
                END
            } catch (error: Throwable) {
                error
            }
            while (!stop.get() && !queue.offer(last, 50, java.util.concurrent.TimeUnit.MILLISECONDS)) {}
        }, name).apply { start() }

        @Suppress("UNCHECKED_CAST")
        fun take(): T? {
            if (ended) return null
            val item = queue.take()
            if (item === END) { ended = true; return null }
            if (item is Throwable) { ended = true; throw item }
            return item as T
        }

        override fun close() {
            stop.set(true)
            thread.join(10_000)
        }

        companion object { private val END = Any() }
    }

    companion object {
        private const val TAG = "AnyaFinish"
        const val FINISH_LOG = "finish.log"

        /** Forget the court's work so far (the corners were tapped again). */
        fun reset(matchID: String) { MatchStore.file(FINISH_LOG, matchID).delete() }
    }
}

/** The far band out of the 4K master, for every pose sample, in timeline order. */
object MasterBandReader {
    private const val TAG = "AnyaMasterBand"

    /**
     * Decode each part (every frame: HEVC is long-GOP) and emit the BT.601 crop
     * `region` (even-aligned) of the frame each pose sample takes -- the first frame
     * at or after the sample, as ProxyRecorder picks frames while recording.
     */
    fun read(manifest: MatchManifest, region: Region, poseStride: Int, start: Int, cancelled: AtomicBoolean,
             emit: (Pair<Int, BgrImage>) -> Unit) {
        val folder = MatchStore.folder(manifest.id)
        for (part in manifest.parts) {
            val end = part.firstSourceFrame + part.frameCount
            if (end <= start || cancelled.get()) continue
            val file = File(folder, part.file)
            if (!file.exists()) continue
            // Pose samples sit on the timeline grid (parts start on it).
            var wanted = maxOf(part.firstSourceFrame, start)
            wanted += (poseStride - (wanted - part.firstSourceFrame) % poseStride) % poseStride
            val resumeSeconds = (wanted - part.firstSourceFrame) / manifest.sourceFPS
            PartDecoder(file, if (resumeSeconds > 2) ((resumeSeconds - 2) * 1e6).toLong() else 0L, region).use { decoder ->
                while (wanted < end && !cancelled.get()) {
                    val decoded = decoder.next { ptsUs ->
                        // Convert only the frames a pose sample takes.
                        part.firstSourceFrame + (ptsUs / 1e6 * manifest.sourceFPS).roundToInt() >= wanted
                    } ?: break
                    val frame = part.firstSourceFrame + (decoded.first / 1e6 * manifest.sourceFPS).roundToInt()
                    val crop = decoded.second ?: continue
                    // Normally one sample; more only if the camera dropped the wanted frame.
                    while (wanted <= frame && wanted < end) {
                        emit(Pair(wanted, crop))
                        wanted += poseStride
                    }
                }
            }
        }
    }

    /** One master part's video, decoded in order, the region converted on request. */
    private class PartDecoder(file: File, seekUs: Long, private val region: Region) : Closeable {
        private val extractor = MediaExtractor()
        private val decoder: MediaCodec
        private val info = MediaCodec.BufferInfo()
        private var inputDone = false
        private var outputDone = false
        private var converter = SwscaleBt601(fullRange = false)

        init {
            extractor.setDataSource(file.path)
            val track = (0 until extractor.trackCount).firstOrNull {
                extractor.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true
            } ?: throw IOException("${file.name} has no video")
            extractor.selectTrack(track)
            if (seekUs > 0) extractor.seekTo(seekUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
            val format = extractor.getTrackFormat(track)
            fullRange(format)?.let { converter = SwscaleBt601(it) }
            format.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            decoder = MediaCodec.createDecoderByType(format.getString(MediaFormat.KEY_MIME)!!)
            decoder.configure(format, null, null, 0)
            decoder.start()
        }

        /**
         * The next frame's presentation time, and its region as BGR when
         * `wanted(pts)` says so (null otherwise); null at the end.
         */
        fun next(wanted: (Long) -> Boolean): Pair<Long, BgrImage?>? {
            while (!outputDone) {
                if (!inputDone) {
                    val index = decoder.dequeueInputBuffer(5_000)
                    if (index >= 0) {
                        val size = extractor.readSampleData(decoder.getInputBuffer(index)!!, 0)
                        if (size < 0) {
                            decoder.queueInputBuffer(index, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            decoder.queueInputBuffer(index, 0, size, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }
                val out = decoder.dequeueOutputBuffer(info, 5_000)
                if (out == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    fullRange(decoder.outputFormat)?.let { converter = SwscaleBt601(it) }
                    continue
                }
                if (out < 0) continue
                if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) outputDone = true
                if (info.size == 0 && outputDone) { decoder.releaseOutputBuffer(out, false); break }
                val pts = info.presentationTimeUs
                var crop: BgrImage? = null
                if (wanted(pts)) {
                    val image = decoder.getOutputImage(out)
                    try { crop = image?.let { toBgr(it) } } finally { image?.close() }
                }
                decoder.releaseOutputBuffer(out, false)
                return Pair(pts, crop)
            }
            return null
        }

        /** The region's planes, packed, through the BT.601 table (only its rows are copied). */
        private fun toBgr(image: Image): BgrImage {
            require(image.format == ImageFormat.YUV_420_888) { "decoder gave format ${image.format}" }
            val r = region
            val left = image.cropRect.left + r.x
            val top = image.cropRect.top + r.y
            val cw = r.width / 2
            val ch = r.height / 2
            fun pack(plane: Image.Plane, w: Int, h: Int, x0: Int, y0: Int): ByteArray {
                val out = ByteArray(w * h)
                val buffer = plane.buffer
                val row = plane.rowStride
                val pixel = plane.pixelStride
                for (y in 0 until h) {
                    val base = (y0 + y) * row + x0 * pixel
                    if (pixel == 1) {
                        buffer.position(base); buffer.get(out, y * w, w)
                    } else {
                        for (x in 0 until w) out[y * w + x] = buffer.get(base + x * pixel)
                    }
                }
                return out
            }
            val planes = image.planes
            val y = pack(planes[0], r.width, r.height, left, top)
            val u = pack(planes[1], cw, ch, left / 2, top / 2)
            val v = pack(planes[2], cw, ch, left / 2, top / 2)
            return BgrImage(r.width, r.height, converter.toBgr(YuvPlanes(r.width, r.height, y, r.width, u, 0, v, 0, cw, 1)))
        }

        private fun fullRange(format: MediaFormat): Boolean? =
            if (format.containsKey(MediaFormat.KEY_COLOR_RANGE)) format.getInteger(MediaFormat.KEY_COLOR_RANGE) == MediaFormat.COLOR_RANGE_FULL
            else null

        override fun close() {
            runCatching { decoder.stop() }
            decoder.release()
            extractor.release()
        }
    }
}
