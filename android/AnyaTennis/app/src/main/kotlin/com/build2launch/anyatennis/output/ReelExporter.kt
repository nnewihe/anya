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

    /**
     * A key frame, from the picture itself. MediaExtractor's SAMPLE_FLAG_SYNC
     * is not trusted: on the fragmented master it is missing from most key
     * frames (seen on a Pixel), which put pieces up to 3 s early. HEVC IRAP
     * types are 16..23, AVC IDR is 5.
     *
     * MediaExtractor hands HEVC/AVC samples out in Annex-B form (each NAL unit
     * after a 00 00 01 or 00 00 00 01 start code), not the MP4's 4-byte length
     * prefixes. An encoder that writes its parameter sets in band puts
     * VPS/SPS/PPS before the picture, so every NAL unit of the sample is looked
     * at, not just the first; reading only the first (as a length-prefix walk
     * of an Annex-B sample does) never saw a key frame there, and the reel came
     * out empty. Length-prefixed samples are still read, should a platform
     * hand those out.
     */
    fun isKeyFrame(data: ByteArray, hevc: Boolean): Boolean {
        fun key(header: Int) = if (hevc) (header shr 1) and 0x3f in 16..23 else header and 0x1f == 5
        // Opening on a 4-byte start code: as a length prefix that is a 1-byte
        // NAL unit, which no picture opens with. (A 3-byte 00 00 01 opening is
        // also a 256..511-byte length prefix, so it is not taken as Annex B.)
        val annexB = data.size >= 4 && data[0].toInt() == 0 && data[1].toInt() == 0 &&
            data[2].toInt() == 0 && data[3].toInt() == 1
        if (annexB) {
            // Emulation prevention keeps 00 00 01 out of NAL payloads.
            var at = 0
            while (at + 3 < data.size) {
                if (data[at].toInt() == 0 && data[at + 1].toInt() == 0 && data[at + 2].toInt() == 1) {
                    if (key(data[at + 3].toInt() and 0xff)) return true
                    at += 3
                } else {
                    at++
                }
            }
            return false
        }
        var at = 0
        while (at + 5 <= data.size) {
            val length = ((data[at].toInt() and 0xff) shl 24) or ((data[at + 1].toInt() and 0xff) shl 16) or
                ((data[at + 2].toInt() and 0xff) shl 8) or (data[at + 3].toInt() and 0xff)
            if (key(data[at + 4].toInt() and 0xff)) return true
            if (length <= 0) break
            at += 4 + length
        }
        return false
    }

    /** A reel the muxer wrote with no video, or no time, is a failure, never "ready". */
    fun checkNotEmpty(videoSamples: Int, durationUs: Long) {
        if (videoSamples <= 0 || durationUs <= 0) throw IOException("Making the reel failed: no video was copied from the recording.")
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
        var videoSamples = 0
        val buffer = ByteBuffer.allocateDirect(8 * 1024 * 1024)
        val info = MediaCodec.BufferInfo()
        val frameUs = (1e6 / manifest.sourceFPS).toLong()
        try {
            // Pieces come in timeline order, so each part's pieces are one run,
            // read front to back by one pass (see Reader).
            var i = 0
            while (i < cuts.size) {
                val part = cuts[i].part
                val run = ArrayList<Piece>()
                while (i < cuts.size && cuts[i].part == part) run += cuts[i++]
                val file = MatchStore.file(manifest.parts[part].file, manifest.id)
                val video = Reader.open(file, "video/") ?: throw IOException("The recording has no video.")
                val audio = Reader.open(file, "audio/")
                try {
                    if (videoOut < 0) {
                        videoOut = muxer.addTrack(video.format)
                        if (audio != null) audioOut = muxer.addTrack(audio.format)
                        muxer.start()
                    }
                    for (cut in run) {
                        val startUs = (cut.start * 1e6).toLong()
                        val endUs = (cut.end * 1e6).toLong()
                        var keyUs = -1L
                        var lastUs = -1L
                        video.copy(startUs, endUs, buffer) { time, size, key ->
                            if (keyUs < 0) keyUs = time
                            info.set(0, size, cursorUs + (time - keyUs), if (key) MediaCodec.BUFFER_FLAG_KEY_FRAME else 0)
                            muxer.writeSampleData(videoOut, buffer, info)
                            videoSamples++
                            lastUs = maxOf(lastUs, time)
                        }
                        if (keyUs < 0) continue   // nothing of this piece is in the file
                        if (audio != null && audioOut >= 0) {
                            audio.copyAudio(keyUs, endUs, buffer) { time, size ->
                                info.set(0, size, cursorUs + (time - keyUs), MediaCodec.BUFFER_FLAG_KEY_FRAME)
                                muxer.writeSampleData(audioOut, buffer, info)
                            }
                        }
                        cursorUs += (lastUs - keyUs) + frameUs
                    }
                } finally {
                    video.close()
                    audio?.close()
                }
            }
            if (videoOut < 0) throw IOException("No points were found in this recording.")
            checkNotEmpty(videoSamples, cursorUs)
            muxer.stop()
        } catch (error: Throwable) {
            runCatching { muxer.release() }
            partial.delete()
            throw if (error is IOException) error else IOException("Making the reel failed: ${error.message}", error)
        }
        muxer.release()
        if (!partial.renameTo(to)) throw IOException("Making the reel failed: could not save it")
    }

    /**
     * One track of a part file, read strictly front to back. The master is a
     * fragmented MP4 with no index, and MediaExtractor cannot seek in one: every
     * seekTo lands on the first sample. So nothing here seeks. The video side
     * keeps the samples since the last key frame (one GOP, about a second) in
     * memory; when a piece starts, that GOP is written first, so the piece
     * opens on the key frame at or before its start, as a seek would have.
     */
    private class Reader(private val extractor: MediaExtractor, val format: MediaFormat) {
        private class Sample(val time: Long, val key: Boolean, val data: ByteArray)
        private val hevc = format.getString(MediaFormat.KEY_MIME) == MediaFormat.MIMETYPE_VIDEO_HEVC
        private val gop = ArrayList<Sample>()

        /** Samples from the key frame at or before `startUs` up to `endUs`, through `write` (data in `buffer`). */
        fun copy(startUs: Long, endUs: Long, buffer: ByteBuffer, write: (time: Long, size: Int, key: Boolean) -> Unit) {
            // Skip ahead, keeping only the current GOP. Payloads are read only
            // within BUFFER_FROM_US of the start, which must exceed the master's
            // key-frame interval (1 s) so a key frame always falls inside it.
            while (true) {
                val time = extractor.sampleTime
                if (time < 0 || time >= startUs) break
                if (time >= startUs - BUFFER_FROM_US) {
                    val sample = read(buffer, time) ?: break
                    if (sample.key) gop.clear()
                    gop += sample
                } else {
                    gop.clear()
                }
                extractor.advance()
            }
            // The GOP is usable only if it opens on a key frame; otherwise (the
            // previous piece ended inside it) the piece starts at the next key.
            var started = gop.firstOrNull()?.key == true
            if (started) for (sample in gop) emit(sample, buffer, write)
            gop.clear()
            while (true) {
                val time = extractor.sampleTime
                if (time < 0 || time >= endUs) break
                val sample = read(buffer, time) ?: break
                if (sample.key) gop.clear()
                started = started || sample.key
                if (started) emit(sample, buffer, write)
                gop += sample   // the next piece may start inside this GOP
                extractor.advance()
            }
        }

        private fun read(buffer: ByteBuffer, time: Long): Sample? {
            buffer.clear()
            val size = extractor.readSampleData(buffer, 0)
            if (size < 0) return null
            val data = ByteArray(size)
            buffer.position(0); buffer.limit(size); buffer.get(data)
            return Sample(time, isKeyFrame(data), data)
        }

        private fun emit(sample: Sample, buffer: ByteBuffer, write: (Long, Int, Boolean) -> Unit) {
            buffer.clear(); buffer.put(sample.data); buffer.flip()
            write(sample.time, sample.data.size, sample.key)
        }

        private fun isKeyFrame(data: ByteArray) = ReelExporter.isKeyFrame(data, hevc)

        /** Audio samples in [fromUs, endUs): every audio frame is a sync frame. */
        fun copyAudio(fromUs: Long, endUs: Long, buffer: ByteBuffer, write: (time: Long, size: Int) -> Unit) {
            while (true) {
                val time = extractor.sampleTime
                if (time < 0 || time >= endUs) break
                if (time >= fromUs) {
                    buffer.clear()
                    val size = extractor.readSampleData(buffer, 0)
                    if (size < 0) break
                    write(time, size)
                }
                extractor.advance()
            }
        }

        fun close() = extractor.release()

        companion object {
            private const val BUFFER_FROM_US = 3_000_000L

            fun open(file: File, kind: String): Reader? {
                val extractor = MediaExtractor()
                extractor.setDataSource(file.path)
                for (i in 0 until extractor.trackCount) {
                    val format = extractor.getTrackFormat(i)
                    if (format.getString(MediaFormat.KEY_MIME)?.startsWith(kind) == true) {
                        extractor.selectTrack(i)
                        return Reader(extractor, format)
                    }
                }
                extractor.release()
                return null
            }
        }
    }
}
