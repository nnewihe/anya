// YuvConversion.kt  --  decoded video -> BGR exactly as perceive.py sees it.
//
// Python reads proxies through cv2.VideoCapture, whose FFmpeg backend
// converts with swscale's table-driven yuv2rgb (libswscale/yuv2rgb.c) and
// the default BT.601 coefficients, whatever the file is tagged with. That is
// reproduced here BIT FOR BIT: on real 960x540 and far-band proxies, both full
// and limited range, every byte equals cv2's (tools/make_perception_fixtures.py,
// YuvConversionTest). Chroma is nearest-neighbour per 2x2 block, as swscale's
// unscaled 4:2:0 path does.
//
// The iOS app converts with vImage's BT.601 matrix instead, which is close
// but not bit-exact. BT.601 rather than the file's BT.709 tag matters: the
// detectors were tuned on these colours (iOS README, "BT.601, not the file's tag").
package com.build2launch.anya2.perception

/** One 4:2:0 frame's three planes as Android hands them over (Image.Plane): any row and pixel strides. */
class YuvPlanes(
    val width: Int, val height: Int,
    val y: ByteArray, val yRowStride: Int,
    val u: ByteArray, val uOffset: Int, val v: ByteArray, val vOffset: Int,
    val chromaRowStride: Int, val chromaPixelStride: Int,   // 1 = I420, 2 = NV12/NV21
) {
    companion object {
        /** A packed yuv420p (I420) frame, as `ffmpeg -pix_fmt yuv420p` writes. */
        fun i420(width: Int, height: Int, data: ByteArray, offset: Int = 0): YuvPlanes {
            val ySize = width * height
            val cw = (width + 1) / 2
            val ch = (height + 1) / 2
            val y = data.copyOfRange(offset, offset + ySize)
            val chroma = data.copyOfRange(offset + ySize, offset + ySize + 2 * cw * ch)
            return YuvPlanes(width, height, y, width, chroma, 0, chroma, cw * ch, cw, 1)
        }
    }
}

/** swscale's BT.601 lookup tables for one range. Build once and reuse. */
class SwscaleBt601(val fullRange: Boolean) {
    private val yTable: IntArray
    private val rV = IntArray(256)
    private val gU = IntArray(256)
    private val gV = IntArray(256)
    private val bU = IntArray(256)

    init {
        // ff_yuv2rgb_coeffs[SWS_CS_DEFAULT] (ITU-R 601): crv, cbu, cgu, cgv.
        var crv = 104597L
        var cbu = 132201L
        var cgu = -25675L
        var cgv = -53279L
        var cy = 1L shl 16
        var oy = 0L
        if (!fullRange) {
            cy = (cy * 255) / 219
            oy = 16L shl 16
        } else {
            crv = (crv * 224) / 255; cbu = (cbu * 224) / 255
            cgu = (cgu * 224) / 255; cgv = (cgv * 224) / 255
        }
        val contrast = 1L shl 16
        val saturation = 1L shl 16
        cy = (cy * contrast) shr 16
        crv = (crv * contrast * saturation) shr 32
        cbu = (cbu * contrast * saturation) shr 32
        cgu = (cgu * contrast * saturation) shr 32
        cgv = (cgv * contrast * saturation) shr 32
        // Scale the chroma coefficients by cy (C division truncates toward zero, as Kotlin's does).
        val divisor = maxOf(cy, 1L)
        crv = (crv * (1L shl 16) + 0x8000) / divisor
        cbu = (cbu * (1L shl 16) + 0x8000) / divisor
        cgu = (cgu * (1L shl 16) + 0x8000) / divisor
        cgv = (cgv * (1L shl 16) + 0x8000) / divisor

        val lumaHeadroom = 512
        val size = 1024 + 2 * lumaHeadroom
        yTable = IntArray(size)
        var yb = -(384L shl 16) - lumaHeadroom * cy - oy
        for (i in 0 until size) {
            yTable[i] = ((yb + 0x8000) shr 16).coerceIn(0, 255).toInt()
            yb += cy
        }
        val yOffset = (if (fullRange) 384 else 326) + lumaHeadroom
        for (c in 0 until 256) {
            rV[c] = (yOffset - (crv shr 9) + ((c * crv) shr 16)).toInt()
            gU[c] = (yOffset - (cgu shr 9) + ((c * cgu) shr 16)).toInt()
            bU[c] = (yOffset - (cbu shr 9) + ((c * cbu) shr 16)).toInt()
            gV[c] = (-(cgv shr 9) + ((c * cgv) shr 16)).toInt()
        }
    }

    /** The frame as packed BGR (cv2's layout), width * height * 3 bytes. */
    fun toBgr(frame: YuvPlanes, out: ByteArray = ByteArray(frame.width * frame.height * 3)): ByteArray {
        val w = frame.width
        for (row in 0 until frame.height) {
            val yRow = row * frame.yRowStride
            val cRow = (row / 2) * frame.chromaRowStride
            var o = row * w * 3
            for (col in 0 until w) {
                val luma = frame.y[yRow + col].toInt() and 0xFF
                val ci = cRow + (col / 2) * frame.chromaPixelStride
                val cu = frame.u[frame.uOffset + ci].toInt() and 0xFF
                val cv = frame.v[frame.vOffset + ci].toInt() and 0xFF
                out[o] = yTable[bU[cu] + luma].toByte()
                out[o + 1] = yTable[gU[cu] + gV[cv] + luma].toByte()
                out[o + 2] = yTable[rV[cv] + luma].toByte()
                o += 3
            }
        }
        return out
    }
}
