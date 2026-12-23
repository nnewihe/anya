// MasterRecorder.kt -- the full-quality recording of one part (MasterRecorder.swift's
// twin): HEVC at the CaptureResolution's bit rate (25 Mbps at 4K, 10 at 1080p),
// or H.264 on a phone without a usable HEVC encoder (MasterCodec),
// with a key frame every second, plus AAC mono 48 kHz at 96 kbps, in a
// FRAGMENTED MP4 (Media3 FragmentedMp4Muxer, 2 s fragments): if the app is
// killed, the file still plays up to the last fragment, so a crash costs seconds
// of the match, not the match.
package com.build2launch.anyatennis.capture

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTimestamp
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaRecorder
import android.opengl.EGLSurface
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import android.view.Surface
import androidx.media3.common.util.MediaFormatUtil
import androidx.media3.muxer.BufferInfo
import androidx.media3.muxer.FragmentedMp4Muxer
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

class MasterRecorder(
    val file: File,
    val width: Int,
    val height: Int,
    val fps: Double,
    /** The encoders to try, best first (MasterCodec.candidates). */
    candidates: List<MasterCodec.Choice>,
    withAudio: Boolean,
    /** Camera timestamps are on CLOCK_BOOTTIME (SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME), else CLOCK_MONOTONIC. */
    private val cameraClockIsBoottime: Boolean,
) {
    private val output = FileOutputStream(file)
    private val muxer = FragmentedMp4Muxer.Builder(output).setFragmentDurationMs(2000).build()
    private val lock = Object()
    private val thread = HandlerThread("anya.master").apply { start() }
    private val handler = Handler(thread.looper)

    private val video: MediaCodec
    /** The encoder that took the master. */
    val codec: MasterCodec.Choice
    val inputSurface: Surface
    private var eglSurface: EGLSurface? = null
    private val audio: AudioPipe? = if (withAudio) runCatching { AudioPipe() }.getOrElse {
        Log.w(TAG, "no microphone; recording without sound", it); null
    } else null

    // Tracks are added once every encoder has said its format; samples wait till then.
    private var videoTrack = -1
    private var audioTrack = -1
    private var videoFormat: MediaFormat? = null
    private var audioFormat: MediaFormat? = null
    private val waiting = ArrayList<Triple<Boolean, ByteArray, BufferInfo>>()   // (isVideo, data, info)
    private var firstTimestamp = -1L
    private var videoDone = CountDownLatch(1)
    @Volatile var error: Throwable? = null
        private set
    @Volatile private var finished = false
    var framesWritten = 0
        private set

    init {
        // Try each encoder until one configures and starts: what they claim is not
        // what they do (MasterCodec). The last resort asks by type, as before.
        val failures = ArrayList<String>()
        var opened: Triple<MediaCodec, MasterCodec.Choice, Surface>? = null
        val tries = candidates.ifEmpty { listOf(MasterCodec.Choice("", MediaFormat.MIMETYPE_VIDEO_AVC, 15_000_000)) }
        for (choice in tries) {
            val codec = try {
                if (choice.name.isEmpty()) MediaCodec.createEncoderByType(choice.mime) else MediaCodec.createByCodecName(choice.name)
            } catch (failure: Exception) {
                failures += "${choice.name.ifEmpty { choice.mime }}: ${reason(failure)}"
                continue
            }
            try {
                codec.setCallback(EncoderCallback(isVideo = true), handler)
                codec.configure(format(choice), null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                val surface = codec.createInputSurface()
                codec.start()
                opened = Triple(codec, choice, surface)
                break
            } catch (failure: Exception) {
                Log.w(TAG, "master: ${choice.name} refused ${width}x$height", failure)
                failures += "${choice.name}: ${reason(failure)}"
                runCatching { codec.release() }
            }
        }
        if (opened == null) {
            runCatching { audio?.release() }
            runCatching { output.close() }
            thread.quitSafely()
            throw IllegalStateException("No video encoder on this phone would record ${width}x$height (tried ${failures.joinToString("; ")})")
        }
        video = opened.first
        codec = opened.second
        inputSurface = opened.third
        Log.i(TAG, "master: ${codec.name} ${codec.mime} ${codec.bitRate / 1_000_000} Mbps ${width}x$height")
        audio?.start()
    }

    private fun reason(failure: Exception) = failure.message?.takeIf { it.isNotBlank() } ?: failure.javaClass.simpleName

    private fun format(choice: MasterCodec.Choice): MediaFormat =
        MediaFormat.createVideoFormat(choice.mime, width, height).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
            if (choice.avcHighProfile) setInteger(MediaFormat.KEY_PROFILE, MediaCodecInfo.CodecProfileLevel.AVCProfileHigh)
            setInteger(MediaFormat.KEY_BIT_RATE, choice.bitRate)             // 4K: ~11 GB an hour; ~15 with the proxies
            setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_VBR)
            setInteger(MediaFormat.KEY_FRAME_RATE, fps.toInt())
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)              // key frame every second: tight passthrough cuts
            setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0)
        }

    /** False once an encoder or the muxer has failed (disk full, encoder error). */
    val isHealthy: Boolean get() = error == null

    // ── video, on the frame thread ────────────────────────────────────────

    fun attach(gl: GlCore) { eglSurface = gl.windowSurface(inputSurface) }

    fun frame(gl: GlCore, draw: FrameDrawer, timestampNanos: Long) {
        val surface = eglSurface ?: return
        if (firstTimestamp < 0) { firstTimestamp = timestampNanos; audio?.alignTo(timestampNanos) }
        gl.makeCurrent(surface)
        draw.full(0, 0, width, height)
        gl.present(surface, timestampNanos - firstTimestamp)
        framesWritten += 1
    }

    fun detach(gl: GlCore) {
        eglSurface?.let { gl.release(it) }
        eglSurface = null
    }

    /** End the part: drain both encoders and close the file. Call after `detach`. */
    fun finish() {
        if (finished) return
        finished = true
        runCatching { video.signalEndOfInputStream() }
        audio?.stop()
        videoDone.await(5, TimeUnit.SECONDS)
        audio?.awaitDrained()
        synchronized(lock) {
            if (videoTrack < 0 && videoFormat != null) addTracks(force = true)
            runCatching { muxer.close() }.onFailure { if (error == null) error = it }
            runCatching { output.fd.sync(); output.close() }
        }
        runCatching { video.stop() }; video.release()
        audio?.release()
        thread.quitSafely()
    }

    private fun addTracks(force: Boolean = false) {
        val videoReady = videoFormat
        if (videoReady == null || (audio != null && audioFormat == null && !force)) return
        videoTrack = muxer.addTrack(MediaFormatUtil.createFormatFromMediaFormat(videoReady))
        audioFormat?.let { audioTrack = muxer.addTrack(MediaFormatUtil.createFormatFromMediaFormat(it)) }
        for ((isVideo, data, info) in waiting) write(isVideo, ByteBuffer.wrap(data), info)
        waiting.clear()
    }

    private fun write(isVideo: Boolean, data: ByteBuffer, info: BufferInfo) {
        val track = if (isVideo) videoTrack else audioTrack
        if (track < 0) return
        try { muxer.writeSampleData(track, data, info) } catch (failure: Throwable) { if (error == null) error = failure }
    }

    /** An encoder's output: formats, then samples, into the muxer (in arrival order). */
    private fun onEncoded(isVideo: Boolean, buffer: ByteBuffer, info: MediaCodec.BufferInfo) {
        if (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0 || info.size == 0) return
        if (!isVideo && info.presentationTimeUs < 0) return   // audio from before the first video frame
        val flags = if (info.flags and MediaCodec.BUFFER_FLAG_KEY_FRAME != 0) 1 else 0   // C.BUFFER_FLAG_KEY_FRAME
        buffer.position(info.offset); buffer.limit(info.offset + info.size)
        synchronized(lock) {
            val media3 = BufferInfo(info.presentationTimeUs, info.size, flags)
            if (videoTrack < 0) {
                waiting += Triple(isVideo, ByteArray(info.size).also { buffer.get(it) }, media3)
                if (waiting.size > 600) addTracks(force = true)   // no audio format in time: video only
            } else {
                write(isVideo, buffer, media3)
            }
        }
    }

    private inner class EncoderCallback(private val isVideo: Boolean) : MediaCodec.Callback() {
        override fun onInputBufferAvailable(codec: MediaCodec, index: Int) {
            if (!isVideo) audio?.fill(codec, index)
        }

        override fun onOutputBufferAvailable(codec: MediaCodec, index: Int, info: MediaCodec.BufferInfo) {
            try {
                codec.getOutputBuffer(index)?.let { onEncoded(isVideo, it, info) }
                codec.releaseOutputBuffer(index, false)
            } catch (failure: Throwable) {
                if (error == null) error = failure
            }
            if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
                if (isVideo) videoDone.countDown() else audio?.drained?.countDown()
            }
        }

        override fun onError(codec: MediaCodec, failure: MediaCodec.CodecException) {
            if (error == null) error = failure
            if (isVideo) videoDone.countDown() else audio?.drained?.countDown()
        }

        override fun onOutputFormatChanged(codec: MediaCodec, format: MediaFormat) {
            synchronized(lock) {
                if (isVideo) videoFormat = format else audioFormat = format
                if (videoTrack < 0) addTracks()
            }
        }
    }

    /** Microphone -> AAC. Timestamps share the camera's clock, relative to the first video frame. */
    private inner class AudioPipe {
        private val sampleRate = 48_000
        @SuppressLint("MissingPermission")   // only made when RECORD_AUDIO is granted
        private val record = AudioRecord(MediaRecorder.AudioSource.CAMCORDER, sampleRate, AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            maxOf(AudioRecord.getMinBufferSize(sampleRate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT), 8192) * 4)
        private val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC)
        private val audioThread = HandlerThread("anya.audio").apply { start() }
        val drained = CountDownLatch(1)
        @Volatile private var stopping = false
        private var endSent = false
        @Volatile private var originNanos = Long.MIN_VALUE   // camera-clock time of the first video frame
        private var framesRead = 0L
        private var firstFrameNanos = Long.MIN_VALUE        // camera-clock time of audio frame 0

        init {
            check(record.state == AudioRecord.STATE_INITIALIZED) { "microphone unavailable" }
            val format = MediaFormat.createAudioFormat(MediaFormat.MIMETYPE_AUDIO_AAC, sampleRate, 1).apply {
                setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC)
                setInteger(MediaFormat.KEY_BIT_RATE, 96_000)
                setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 16384)
            }
            codec.setCallback(EncoderCallback(isVideo = false), Handler(audioThread.looper))
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        }

        fun start() { record.startRecording(); codec.start() }
        fun alignTo(videoNanos: Long) { originNanos = videoNanos }
        fun stop() { stopping = true }
        fun awaitDrained() { drained.await(3, TimeUnit.SECONDS) }

        fun fill(codec: MediaCodec, index: Int) {
            if (endSent) return
            val buffer = codec.getInputBuffer(index) ?: return
            val read = record.read(buffer, minOf(buffer.capacity(), 8192))
            if (firstFrameNanos == Long.MIN_VALUE) firstFrameNanos = firstFrameTime()
            val origin = originNanos
            val atNanos = firstFrameNanos + framesRead * 1_000_000_000L / sampleRate
            val pts = if (origin == Long.MIN_VALUE) -1 else (atNanos - origin) / 1000
            if (read > 0) framesRead += read / 2
            endSent = stopping
            codec.queueInputBuffer(index, 0, maxOf(read, 0), pts,
                if (endSent) MediaCodec.BUFFER_FLAG_END_OF_STREAM else 0)
        }

        /** When frame 0 was captured, on the camera's clock. */
        private fun firstFrameTime(): Long {
            val stamp = AudioTimestamp()
            val base = if (cameraClockIsBoottime) AudioTimestamp.TIMEBASE_BOOTTIME else AudioTimestamp.TIMEBASE_MONOTONIC
            if (record.getTimestamp(stamp, base) == AudioRecord.SUCCESS) {
                return stamp.nanoTime - stamp.framePosition * 1_000_000_000L / sampleRate
            }
            return if (cameraClockIsBoottime) SystemClock.elapsedRealtimeNanos() else System.nanoTime()
        }

        fun release() {
            runCatching { record.stop() }; record.release()
            runCatching { codec.stop() }; codec.release()
            audioThread.quitSafely()
        }
    }

    companion object { private const val TAG = "AnyaMaster" }
}
