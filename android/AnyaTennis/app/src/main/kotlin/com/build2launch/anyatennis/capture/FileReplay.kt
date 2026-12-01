// FileReplay.kt -- DEBUG: a whole match from a video file through the REAL
// recording path (FileReplay.swift's twin). The decoder renders into the frame
// pipeline's input surface exactly where the camera would, so the master, the
// proxies, analysis and the reel all run as they do live; only the picture's
// source differs. Frames carry the file's timestamps, so the timeline is the
// file's. One frame at a time: the next is released only after the pipeline
// has drawn the last, so nothing is dropped however slow the phone is.
package com.build2launch.anyatennis.capture

import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import com.build2launch.anya2.perception.BgrImage
import java.io.File
import java.util.concurrent.Semaphore
import java.util.concurrent.TimeUnit

object FileReplay {
    class Format(val width: Int, val height: Int, val fps: Double)

    fun format(file: File): Format {
        val extractor = MediaExtractor().apply { setDataSource(file.path) }
        try {
            val track = videoTrack(extractor)
            val format = extractor.getTrackFormat(track)
            val rotation = if (format.containsKey(MediaFormat.KEY_ROTATION)) format.getInteger(MediaFormat.KEY_ROTATION) else 0
            require(rotation % 180 == 0) { "replay files must be landscape" }
            return Format(format.getInteger(MediaFormat.KEY_WIDTH), format.getInteger(MediaFormat.KEY_HEIGHT), frameRate(extractor, track))
        } finally {
            extractor.release()
        }
    }

    /**
     * Decode `file` into `pipeline`. `speed` 1 = real time, 0 = as fast as the
     * pipeline draws. `firstFrame` gets the first picture (the calibration
     * frame) and starts the recording before the rest is played.
     */
    fun play(file: File, pipeline: FramePipeline, speed: Double, firstFrame: (BgrImage) -> Unit) {
        val extractor = MediaExtractor().apply { setDataSource(file.path) }
        val track = videoTrack(extractor)
        extractor.selectTrack(track)
        val format = extractor.getTrackFormat(track)
        val decoder = MediaCodec.createDecoderByType(format.getString(MediaFormat.KEY_MIME)!!)
        val drawn = Semaphore(0)
        pipeline.onFrameDrawn = { drawn.release() }
        decoder.configure(format, pipeline.inputSurface, null, 0)
        decoder.start()
        val info = MediaCodec.BufferInfo()
        var inputDone = false
        var first = true
        var calibration: BgrImage? = null
        pipeline.requestNear { calibration = it }
        val startNanos = System.nanoTime()
        var firstPts = -1L
        try {
            while (true) {
                if (!inputDone) {
                    val index = decoder.dequeueInputBuffer(10_000)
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
                val out = decoder.dequeueOutputBuffer(info, 10_000)
                if (out < 0) continue
                if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
                    decoder.releaseOutputBuffer(out, false)
                    break
                }
                if (firstPts < 0) firstPts = info.presentationTimeUs
                if (speed > 0) {
                    val due = startNanos + ((info.presentationTimeUs - firstPts) * 1000 / speed).toLong()
                    val wait = due - System.nanoTime()
                    if (wait > 0) Thread.sleep(wait / 1_000_000, (wait % 1_000_000).toInt())
                }
                decoder.releaseOutputBuffer(out, info.presentationTimeUs * 1000)
                drawn.tryAcquire(5, TimeUnit.SECONDS)
                if (first) {
                    first = false
                    firstFrame(calibration ?: error("the first frame was not drawn"))
                }
            }
        } finally {
            pipeline.onFrameDrawn = null
            runCatching { decoder.stop() }
            decoder.release()
            extractor.release()
        }
    }

    /**
     * The exact frame rate, as cv2's CAP_PROP_FPS reports it (59.94..., not the
     * container's rounded 60): measured from the first frames' timestamps and
     * snapped to the standard rate it is. The timeline is frames / fps, so a
     * rounded rate would stretch it by 0.1% (see memory "Multi-GoPro join").
     */
    private fun frameRate(extractor: MediaExtractor, track: Int): Double {
        extractor.selectTrack(track)
        val times = ArrayList<Long>()
        while (times.size < 240 && extractor.sampleTime >= 0) { times += extractor.sampleTime; extractor.advance() }
        times.sort()
        val measured = if (times.size > 1) (times.size - 1) * 1e6 / (times.last() - times.first()) else 30.0
        val standard = listOf(24000.0 / 1001, 24.0, 25.0, 30000.0 / 1001, 30.0, 50.0, 60000.0 / 1001, 60.0,
            120000.0 / 1001, 120.0, 240000.0 / 1001, 240.0)
        return standard.minBy { kotlin.math.abs(it - measured) }.takeIf { kotlin.math.abs(it - measured) / it < 0.0005 } ?: measured
    }

    private fun videoTrack(extractor: MediaExtractor): Int =
        (0 until extractor.trackCount).firstOrNull {
            extractor.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true
        } ?: error("no video track")
}
