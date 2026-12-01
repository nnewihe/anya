// ProxySegmentReader.kt -- decodes one proxy segment to BGR frames, each with the
// pose sample it belongs to (from its timestamp: ProxyRecorder writes sample k at
// k / pose-fps seconds). The YUV -> BGR step is swscale's BT.601 table, the
// conversion Python's cv2 decoder applies, honouring the stream's colour range
// and ignoring its tagged matrix (as the iOS reader does).
package com.build2launch.anyatennis.analysis

import android.graphics.ImageFormat
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import com.build2launch.anya2.perception.BgrImage
import com.build2launch.anya2.perception.SwscaleBt601
import com.build2launch.anya2.perception.YuvPlanes
import java.io.Closeable
import java.io.File
import java.io.IOException

class ProxySegmentReader(file: File, private val poseFPS: Double) : Closeable {
    private val extractor = MediaExtractor()
    private val decoder: MediaCodec
    private val info = MediaCodec.BufferInfo()
    private var inputDone = false
    private var outputDone = false
    private var converter: SwscaleBt601? = null

    init {
        extractor.setDataSource(file.path)
        val track = (0 until extractor.trackCount).firstOrNull {
            extractor.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true
        } ?: throw IOException("${file.name} has no video")
        extractor.selectTrack(track)
        val format = extractor.getTrackFormat(track)
        converter = SwscaleBt601(isFullRange(format) ?: false)
        format.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
        decoder = MediaCodec.createDecoderByType(format.getString(MediaFormat.KEY_MIME)!!)
        decoder.configure(format, null, null, 0)
        decoder.start()
    }

    /** The next frame and its sample number within the segment, or null at the end. */
    fun next(): Pair<Int, BgrImage>? {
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
                isFullRange(decoder.outputFormat)?.let { converter = SwscaleBt601(it) }
                continue
            }
            if (out < 0) continue
            if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) outputDone = true
            if (info.size == 0 && outputDone) { decoder.releaseOutputBuffer(out, false); break }
            val image = decoder.getOutputImage(out)
            val frame = try { image?.let { toBgr(it) } } finally { image?.close(); decoder.releaseOutputBuffer(out, false) }
            if (frame != null) return Pair(Math.round(info.presentationTimeUs / 1e6 * poseFPS).toInt(), frame)
        }
        return null
    }

    /** The visible (crop) region's planes, packed, through the BT.601 table. */
    private fun toBgr(image: Image): BgrImage {
        require(image.format == ImageFormat.YUV_420_888) { "decoder gave format ${image.format}" }
        val crop = image.cropRect
        val width = crop.width()
        val height = crop.height()
        val cw = (width + 1) / 2
        val ch = (height + 1) / 2
        val planes = image.planes
        fun pack(plane: Image.Plane, w: Int, h: Int, left: Int, top: Int): ByteArray {
            val out = ByteArray(w * h)
            val buffer = plane.buffer
            val row = plane.rowStride
            val pixel = plane.pixelStride
            for (y in 0 until h) {
                val base = (top + y) * row + left * pixel
                if (pixel == 1) {
                    buffer.position(base); buffer.get(out, y * w, w)
                } else {
                    for (x in 0 until w) out[y * w + x] = buffer.get(base + x * pixel)
                }
            }
            return out
        }
        val y = pack(planes[0], width, height, crop.left, crop.top)
        val u = pack(planes[1], cw, ch, crop.left / 2, crop.top / 2)
        val v = pack(planes[2], cw, ch, crop.left / 2, crop.top / 2)
        val yuv = YuvPlanes(width, height, y, width, u, 0, v, 0, cw, 1)
        val converter = converter ?: SwscaleBt601(fullRange = false).also { converter = it }
        return BgrImage(width, height, converter.toBgr(yuv))
    }

    private fun isFullRange(format: MediaFormat): Boolean? =
        if (format.containsKey(MediaFormat.KEY_COLOR_RANGE)) format.getInteger(MediaFormat.KEY_COLOR_RANGE) == MediaFormat.COLOR_RANGE_FULL
        else null

    override fun close() {
        runCatching { decoder.stop() }
        decoder.release()
        extractor.release()
    }
}
