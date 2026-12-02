// ProxyRecorder.kt -- what live analysis reads (ProxyRecorder.swift's twin): the
// pose-sample frames (every 2nd frame at 30 fps = 15 Hz) as small H.264
// streams, cut into ~2-second segment files:
//   proxies/near-00001.mp4   960x540 whole frame
//   proxies/far-00001.mp4    the far band, native resolution (court marked
//                            before recording only)
// Segments let analysis run behind the camera without holding frames in memory,
// survive a kill (finished segments are on disk), and hold the same pictures as
// Python's _proxy540.mp4 / _farband.mp4. The far band needs the court: when it
// is tapped after Stop there is no far stream, and the court finisher crops the
// band from the master instead.
//
// Frames are placed on the timeline by their timestamp, not by counting: if the
// camera drops a frame, later frames keep their true source-frame numbers, and
// a missed sample is filled with the next frame.
//
// Cutting: each stream is ONE encoder for the whole part (re-creating encoders
// every 2 s is slow and some phones cap instances). A file can only start on a
// key frame of every stream, so a key frame is requested at each nominal cut
// (every 30 samples); the cut lands on the first sample that is a key frame in
// all of them, normally the nominal one, else a sample or two later. The segment
// record says how many samples each file pair holds; file timestamps are
// (sample - first sample) / pose fps, as the reader expects.
package com.build2launch.anyatennis.capture

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.opengl.EGLSurface
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.view.Surface
import com.build2launch.anyatennis.storage.MatchManifest
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.roundToLong

class ProxyRecorder(
    private val folder: File,
    /** The far band to record as its own stream, or null (court tapped after Stop). */
    private val band: BandRect?,
    private val sourceFPS: Double,
    val poseStride: Int,
    private val firstSourceFrame: Int,    // where this part starts on the timeline
    firstSegmentIndex: Int,
    /** Called in timeline order, off the frame thread, once a segment's files are complete. */
    private val onSegment: (MatchManifest.Segment) -> Unit,
) {
    /** The far band in source pixels, encoded size (even). */
    data class BandRect(val x: Int, val y: Int, val width: Int, val height: Int)

    private val poseFPS = sourceFPS / poseStride
    private val thread = HandlerThread("anya.proxies").apply { start() }
    private val handler = Handler(thread.looper)
    private val near = Stream("near", 960, 540, 4_000_000)
    private val far = band?.let { Stream("far", it.width, it.height, 5_000_000) }
    private val streams = listOfNotNull(near, far)
    private val handOn = Executors.newSingleThreadExecutor()
    private val lock = Object()

    private var firstTimestamp = -1L
    private var nextSample = firstSourceFrame    // next pose-sample source frame wanted
    private var nextSegmentIndex = firstSegmentIndex
    private var current: OpenSegment? = null
    private var nextCut = 0                      // sample number (within the part) a cut is due at
    @Volatile var error: Throwable? = null
        private set

    val isHealthy: Boolean get() = error == null

    init {
        streams.forEach { it.start() }
    }

    /** The timeline frame of a camera frame. */
    fun sourceFrame(timestampNanos: Long): Int {
        if (firstTimestamp < 0) firstTimestamp = timestampNanos
        return firstSourceFrame + ((timestampNanos - firstTimestamp) / 1e9 * sourceFPS).let { Math.round(it).toInt() }
    }

    // ── on the frame thread ───────────────────────────────────────────────

    fun attach(gl: GlCore) { streams.forEach { it.attach(gl) } }

    /** Feed every camera frame, in order. Normally one sample; more only if the camera dropped the wanted frame. */
    fun frame(gl: GlCore, draw: FrameDrawer, sourceFrame: Int) {
        while (nextSample <= sourceFrame) {
            val sample = (nextSample - firstSourceFrame) / poseStride
            val pts = (sample / poseFPS * 1e9).roundToLong()
            if (sample % SAMPLES_PER_SEGMENT == 0 && sample > 0) streams.forEach { it.requestKeyFrame() }
            near.surface?.let { gl.makeCurrent(it); draw.near(); gl.present(it, pts) }
            if (band != null) far?.surface?.let { gl.makeCurrent(it); draw.crop(band.x, band.y, band.width, band.height); gl.present(it, pts) }
            nextSample += poseStride
        }
    }

    fun detach(gl: GlCore) { streams.forEach { it.detach(gl) } }

    /** End of the part: drain the encoders, close the open segment, and wait until every segment is handed on. */
    fun finish() {
        streams.forEach { it.endInput() }
        streams.forEach { it.awaitEnd() }
        synchronized(lock) {
            cut(force = true)
            closeSegment()
        }
        streams.forEach { it.release() }
        handOn.shutdown()
        handOn.awaitTermination(30, TimeUnit.SECONDS)
        thread.quitSafely()
    }

    // ── cutting, on the encoders' thread ─────────────────────────────────

    private class Encoded(val sample: Int, val key: Boolean, val data: ByteArray)

    private class OpenSegment(val index: Int, val firstSample: Int, val near: SegmentFile, val far: SegmentFile?)

    /** Write what the streams have produced, cutting where every stream has a key frame. */
    private fun cut(force: Boolean = false) {
        while (true) {
            val n = near.queue.firstOrNull()
            val f = far?.queue?.firstOrNull()
            if (n == null && f == null) return
            if (!force && (n == null || (far != null && f == null))) return
            val sample = minOf(n?.sample ?: Int.MAX_VALUE, f?.sample ?: Int.MAX_VALUE)
            if (current == null || (sample >= nextCut && !force)) {
                val allKey = n?.sample == sample && n.key && (far == null || (f?.sample == sample && f.key))
                if (allKey) {
                    closeSegment()
                    openSegment(sample)
                } else if (current != null) {
                    // Not a key frame in every stream: ask again, and try the next sample.
                    streams.forEach { it.requestKeyFrame() }
                    nextCut = sample + 1
                } else {
                    // No segment can open here (a part's first frames are key frames
                    // in every stream, so this is only a frame an encoder dropped).
                    if (n?.sample == sample) near.queue.removeFirst()
                    if (f?.sample == sample) far!!.queue.removeFirst()
                    continue
                }
            }
            val segment = current ?: return
            if (n?.sample == sample) segment.near.write(near.queue.removeFirst(), sample - segment.firstSample)
            if (f?.sample == sample) segment.far?.write(far!!.queue.removeFirst(), sample - segment.firstSample)
        }
    }

    private fun openSegment(sample: Int) {
        val index = nextSegmentIndex++
        try {
            current = OpenSegment(index, sample,
                SegmentFile(File(folder, MatchManifest.nearFile(index)), near.format!!, poseFPS),
                far?.let { SegmentFile(File(folder, MatchManifest.farFile(index)), it.format!!, poseFPS) })
        } catch (failure: Throwable) {
            if (error == null) error = failure
            current = null
        }
        nextCut = (sample / SAMPLES_PER_SEGMENT + 1) * SAMPLES_PER_SEGMENT
    }

    private fun closeSegment() {
        val segment = current ?: return
        current = null
        val count = maxOf(segment.near.lastSample, segment.far?.lastSample ?: -1) + 1
        val okNear = segment.near.close()
        val okFar = segment.far?.close() ?: true
        if (!okNear || !okFar || count <= 0) return
        val record = MatchManifest.Segment(
            index = segment.index, firstSourceFrame = firstSourceFrame + segment.firstSample * poseStride, count = count,
            nearFile = MatchManifest.nearFile(segment.index),
            farFile = if (segment.far != null) MatchManifest.farFile(segment.index) else null)
        handOn.execute { onSegment(record) }
    }

    /** One H.264 encoder fed from a GL surface. */
    private inner class Stream(val name: String, val width: Int, val height: Int, bitRate: Int) {
        val codec: MediaCodec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
        val input: Surface
        var surface: EGLSurface? = null
        @Volatile var format: MediaFormat? = null
        val queue = ArrayDeque<Encoded>()
        private val ended = CountDownLatch(1)

        init {
            val config = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                setInteger(MediaFormat.KEY_BIT_RATE, bitRate)
                setInteger(MediaFormat.KEY_FRAME_RATE, 15)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2)
                setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0)
                setInteger(MediaFormat.KEY_PROFILE, MediaCodecInfo.CodecProfileLevel.AVCProfileHigh)
                setInteger(MediaFormat.KEY_LEVEL, MediaCodecInfo.CodecProfileLevel.AVCLevel4)
            }
            codec.setCallback(object : MediaCodec.Callback() {
                override fun onInputBufferAvailable(codec: MediaCodec, index: Int) {}
                override fun onOutputBufferAvailable(codec: MediaCodec, index: Int, info: MediaCodec.BufferInfo) {
                    try {
                        if (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG == 0 && info.size > 0) {
                            val buffer = codec.getOutputBuffer(index)!!
                            buffer.position(info.offset); buffer.limit(info.offset + info.size)
                            val sample = Math.round(info.presentationTimeUs / 1e6 * poseFPS).toInt()
                            val encoded = Encoded(sample, info.flags and MediaCodec.BUFFER_FLAG_KEY_FRAME != 0,
                                ByteArray(info.size).also { buffer.get(it) })
                            synchronized(lock) { queue.addLast(encoded); cut() }
                        }
                        codec.releaseOutputBuffer(index, false)
                    } catch (failure: Throwable) {
                        if (error == null) error = failure
                    }
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) ended.countDown()
                }
                override fun onError(codec: MediaCodec, failure: MediaCodec.CodecException) {
                    Log.e(TAG, "$name encoder failed", failure)
                    if (error == null) error = failure
                    ended.countDown()
                }
                override fun onOutputFormatChanged(codec: MediaCodec, newFormat: MediaFormat) { format = newFormat }
            }, handler)
            try {
                codec.configure(config, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            } catch (failure: Throwable) {
                // Some encoders refuse High@4.1 at an odd band size: take their defaults.
                config.removeKey(MediaFormat.KEY_PROFILE); config.removeKey(MediaFormat.KEY_LEVEL)
                codec.configure(config, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            }
            input = codec.createInputSurface()
        }

        fun start() = codec.start()
        fun attach(gl: GlCore) { surface = gl.windowSurface(input) }
        fun detach(gl: GlCore) { surface?.let { gl.release(it) }; surface = null }
        fun requestKeyFrame() {
            runCatching { codec.setParameters(Bundle().apply { putInt(MediaCodec.PARAMETER_KEY_REQUEST_SYNC_FRAME, 0) }) }
        }
        fun endInput() { runCatching { codec.signalEndOfInputStream() } }
        fun awaitEnd() { ended.await(5, TimeUnit.SECONDS) }
        fun release() { runCatching { codec.stop() }; codec.release(); input.release() }
    }

    /** One segment file of one stream. */
    private class SegmentFile(val file: File, format: MediaFormat, private val poseFPS: Double) {
        private val muxer = MediaMuxer(file.path, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        private val track = muxer.addTrack(format)
        private val info = MediaCodec.BufferInfo()
        private var failed = false
        var lastSample = -1
            private set

        init { muxer.start() }

        fun write(frame: Encoded, sampleInSegment: Int) {
            if (failed || sampleInSegment <= lastSample) return
            try {
                info.set(0, frame.data.size, (sampleInSegment / poseFPS * 1e6).roundToLong(),
                    if (frame.key) MediaCodec.BUFFER_FLAG_KEY_FRAME else 0)
                muxer.writeSampleData(track, ByteBuffer.wrap(frame.data), info)
                lastSample = sampleInSegment
            } catch (error: Throwable) {
                failed = true
            }
        }

        /** Whether the file was written completely. */
        fun close(): Boolean {
            val ok = runCatching { muxer.stop() }.isSuccess && !failed && lastSample >= 0
            runCatching { muxer.release() }
            if (!ok) file.delete()
            return ok
        }
    }

    companion object {
        const val SAMPLES_PER_SEGMENT = 30   // 2 s at 15 Hz
        private const val TAG = "AnyaProxies"
    }
}
