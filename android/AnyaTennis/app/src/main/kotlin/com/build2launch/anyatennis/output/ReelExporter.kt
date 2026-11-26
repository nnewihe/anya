// ReelExporter.kt -- cuts the highlight reel out of the master recording
// (ReelExporter.swift's twin): the orchestrator's segments, in order, butted
// together. PASSTHROUGH -- the picture is not re-encoded, so a 2-hour match's
// reel is ready in seconds and keeps full quality.
//
// A cut can only start on a key frame, so each piece starts at the key frame
// at or before its start (at most a second early: the master has a key frame
// every second). iOS hides that lead-in with an edit list; MediaMuxer cannot
// write one, so on Android it plays. Audio is cut from the same instant.
//
// The orchestrator's times are on the match TIMELINE: all parts joined end to
// end. A segment that straddles the seam between two parts is cut from both.
package com.build2launch.anyatennis.output

import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMuxer
import com.build2launch.anyatennis.storage.MatchManifest
import com.build2launch.anyatennis.storage.MatchStore
import java.io.File
import java.io.IOException
import java.nio.ByteBuffer

object ReelExporter {
    class Piece(val part: Int, val start: Double, val end: Double)

    /** Timeline seconds -> (part, seconds into that part's file) pieces. */
    fun pieces(segments: List<Pair<Double, Double>>, parts: List<MatchManifest.Part>, fps: Double): List<Piece> {
        val out = ArrayList<Piece>()
        for ((segmentStart, segmentEnd) in segments) {
            parts.forEachIndexed { i, part ->
                val partStart = part.firstSourceFrame / fps
                val partEnd = partStart + part.frameCount / fps
                val start = maxOf(segmentStart, partStart)
                val end = minOf(segmentEnd, partEnd)
                if (end > start) out += Piece(i, start - partStart, end - partStart)
            }
        }
        return out
    }

    fun export(manifest: MatchManifest, segments: List<Pair<Double, Double>>, to: File) {
        val cuts = pieces(segments, manifest.parts, manifest.sourceFPS)
        if (cuts.isEmpty()) throw IOException("No points were found in this recording.")
        val partial = File(to.parentFile, to.name + ".partial")
        partial.delete()
        val muxer = MediaMuxer(partial.path, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        var videoOut = -1
        var audioOut = -1
        var cursorUs = 0L
        val buffer = ByteBuffer.allocateDirect(8 * 1024 * 1024)
        val info = MediaCodec.BufferInfo()
        try {
            for (cut in cuts) {
                val file = MatchStore.file(manifest.parts[cut.part].file, manifest.id)
                val (video, videoTrack, videoFormat) = open(file, "video/") ?: throw IOException("The recording has no video.")
                val audio = open(file, "audio/")
                if (videoOut < 0) {
                    videoOut = muxer.addTrack(videoFormat)
                    if (audio != null) audioOut = muxer.addTrack(audio.third)
                    muxer.start()
                }
                val startUs = (cut.start * 1e6).toLong()
                val endUs = (cut.end * 1e6).toLong()
                video.selectTrack(videoTrack)
                val keyUs = seekToKeyFrame(video, startUs)
                var lastUs = keyUs
                while (true) {
                    val time = video.sampleTime
                    if (time < 0 || time >= endUs) break
                    val size = video.readSampleData(buffer, 0)
                    if (size < 0) break
                    val key = video.sampleFlags and MediaExtractor.SAMPLE_FLAG_SYNC != 0
                    info.set(0, size, cursorUs + (time - keyUs), if (key) MediaCodec.BUFFER_FLAG_KEY_FRAME else 0)
                    muxer.writeSampleData(videoOut, buffer, info)
                    lastUs = maxOf(lastUs, time)
                    video.advance()
                }
                val frameUs = (1e6 / manifest.sourceFPS).toLong()
                if (audio != null && audioOut >= 0) {
                    val (extractor, track, _) = audio
                    extractor.selectTrack(track)
                    extractor.seekTo(keyUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
                    while (true) {
                        val time = extractor.sampleTime
                        if (time < 0 || time >= endUs) break
                        if (time >= keyUs) {
                            val size = extractor.readSampleData(buffer, 0)
                            if (size < 0) break
                            info.set(0, size, cursorUs + (time - keyUs), MediaCodec.BUFFER_FLAG_KEY_FRAME)
                            muxer.writeSampleData(audioOut, buffer, info)
                        }
                        extractor.advance()
                    }
                    extractor.release()
                }
                video.release()
                cursorUs += (lastUs - keyUs) + frameUs
            }
            muxer.stop()
        } catch (error: Throwable) {
            runCatching { muxer.release() }
            partial.delete()
            throw if (error is IOException) error else IOException("Making the reel failed: ${error.message}", error)
        }
        muxer.release()
        if (!partial.renameTo(to)) throw IOException("Making the reel failed: could not save it")
    }

    private fun open(file: File, kind: String): Triple<MediaExtractor, Int, MediaFormat>? {
        val extractor = MediaExtractor()
        extractor.setDataSource(file.path)
        for (i in 0 until extractor.trackCount) {
            val format = extractor.getTrackFormat(i)
            if (format.getString(MediaFormat.KEY_MIME)?.startsWith(kind) == true) return Triple(extractor, i, format)
        }
        extractor.release()
        return null
    }

    /**
     * Position `extractor` on the last key frame at or before `targetUs`, and
     * return its time. Fragmented files without an index can seek badly, so
     * a seek that lands after the target is redone by reading from the start.
     */
    private fun seekToKeyFrame(extractor: MediaExtractor, targetUs: Long): Long {
        extractor.seekTo(targetUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
        val landed = extractor.sampleTime
        if (landed in 0..targetUs && extractor.sampleFlags and MediaExtractor.SAMPLE_FLAG_SYNC != 0) return landed
        extractor.seekTo(0, MediaExtractor.SEEK_TO_CLOSEST_SYNC)
        var lastKey = -1L
        while (extractor.sampleTime in 0..targetUs) {
            if (extractor.sampleFlags and MediaExtractor.SAMPLE_FLAG_SYNC != 0) lastKey = extractor.sampleTime
            extractor.advance()
        }
        val key = maxOf(lastKey, 0L)
        extractor.seekTo(key, MediaExtractor.SEEK_TO_CLOSEST_SYNC)
        // Walk forward to exactly that key frame if the seek fell short.
        while (extractor.sampleTime in 0 until key) extractor.advance()
        return extractor.sampleTime.coerceAtLeast(0)
    }
}
