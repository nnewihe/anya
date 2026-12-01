// The letterbox, rewritten for speed, must give the bytes the straightforward
// port gave (kept below as the reference; it matched cv2 on the fixture frames).
package com.build2launch.anya2.perception

import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Test
import kotlin.math.floor
import kotlin.random.Random

class LetterboxEquivalenceTest {
    @Test
    fun fastLetterboxMatchesTheReference() {
        val random = Random(7)
        // The app's sizes (near 960x540, far bands) plus odd ones, up and down scaling.
        val sizes = listOf(960 to 540, 1098 to 314, 1152 to 320, 549 to 157, 300 to 80, 1900 to 1000, 641 to 383, 2 to 2)
        for ((w, h) in sizes) for (imgsz in listOf(640, 960)) {
            val image = BgrImage(w, h, ByteArray(w * h * 3).also { random.nextBytes(it) })
            val geometry = LetterboxGeometry(w, h, imgsz)
            val reused = BgrImage(geometry.inputWidth, geometry.inputHeight)
            repeat(2) {   // twice: the second run uses the cached taps and a reused output
                assertArrayEquals(referenceLetterbox(image, geometry).pixels, letterbox(image, geometry, out = reused).pixels, "${w}x$h @ $imgsz")
            }
            val region = Region(w / 5, h / 7, maxOf(1, w / 2), maxOf(1, h / 2))
            val rg = LetterboxGeometry(region.width, region.height, imgsz)
            assertArrayEquals(referenceLetterbox(image, rg, region).pixels, letterbox(image, rg, region).pixels, "${w}x$h region @ $imgsz")
        }
    }
}

// ---- the reference: UltralyticsLetterbox.kt before the speed-up

/** Letterbox a BGR frame (or a region of it) into a new BGR image of the geometry's input size. */
fun referenceLetterbox(source: BgrImage, geometry: LetterboxGeometry, region: Region = Region(0, 0, source.width, source.height),
              out: BgrImage = BgrImage(geometry.inputWidth, geometry.inputHeight)): BgrImage {
    java.util.Arrays.fill(out.pixels, 114.toByte())
    val columns = ref_columnTaps(region.width, geometry.resizedWidth)
    val rows = ref_rowTaps(region.height, geometry.resizedHeight)
    val upper = IntArray(geometry.resizedWidth * 3)
    val lower = IntArray(geometry.resizedWidth * 3)
    val src = source.pixels
    val sourceStride = source.width * 3

    /** The horizontal pass of one source row (clamped into the region). */
    fun horizontal(sourceRow: Int, into: IntArray) {
        val line = (region.y + sourceRow.coerceIn(0, region.height - 1)) * sourceStride + region.x * 3
        for (x in columns.indices) {
            val tap = columns[x]
            val next = minOf(tap.index + 1, region.width - 1)
            for (channel in 0 until 3) {
                into[x * 3 + channel] = (src[line + tap.index * 3 + channel].toInt() and 0xFF) * tap.weight0 +
                    (src[line + next * 3 + channel].toInt() and 0xFF) * tap.weight1
            }
        }
    }
    val outStride = geometry.inputWidth * 3
    for (y in rows.indices) {
        val tap = rows[y]
        horizontal(tap.index, upper)
        horizontal(tap.index + 1, lower)
        val row = (y + geometry.padTop) * outStride + geometry.padLeft * 3
        for (i in 0 until geometry.resizedWidth * 3) {
            out.pixels[row + i] = ref_verticalBlend(upper[i], lower[i], tap.weight0, tap.weight1).toByte()
        }
    }
    return out
}

// ---- cv2.resize(INTER_LINEAR) on 8-bit images, bit for bit
//
// Bit for bit, not just bilinear: the far player is small and borderline, and
// a +-1 grey-level difference in the input moved a far confidence by 0.02 and
// a keypoint by 9 px. OpenCV's 8-bit path is fixed point: weights rounded to
// 1/2048, the horizontal pass sums in ints, and the vertical pass
// (VResizeLinearVec_32s8u) shifts by 4, keeps the high 16 bits of each
// product, adds with int16 saturation and rounds off the last 2 bits.

private class RefTap(val index: Int, val weight0: Int, val weight1: Int)

/** Where destination coordinate d samples the source, in OpenCV's float32 arithmetic. */
private fun ref_sourcePosition(d: Int, scale: Double): Pair<Int, Float> {
    val f = ((d + 0.5) * scale - 0.5).toFloat()
    val index = floor(f).toInt()
    return Pair(index, f - index.toFloat())
}

private fun ref_fixedPointWeights(fraction: Float): Pair<Int, Int> =
    Pair(Math.rint(((1f - fraction) * 2048f).toDouble()).toInt(), Math.rint((fraction * 2048f).toDouble()).toInt())

/** Columns: before the first pixel all weight goes on pixel 0, past the last all weight on the last. */
private fun ref_columnTaps(source: Int, destination: Int): List<RefTap> {
    val scale = source.toDouble() / destination
    return (0 until destination).map { d ->
        var (index, fraction) = ref_sourcePosition(d, scale)
        if (index < 0) { fraction = 0f; index = 0 }
        if (index + 1 >= source) { fraction = 0f; index = source - 1 }
        val (w0, w1) = ref_fixedPointWeights(fraction)
        RefTap(index, w0, w1)
    }
}

/**
 * Rows are NOT clamped like columns: OpenCV keeps the computed weights and
 * only clamps which source rows it reads. The two weights can then sum to
 * 2047 or 2049, and that shows in the output.
 */
private fun ref_rowTaps(source: Int, destination: Int): List<RefTap> {
    val scale = source.toDouble() / destination
    return (0 until destination).map { d ->
        val (index, fraction) = ref_sourcePosition(d, scale)
        val (w0, w1) = ref_fixedPointWeights(fraction)
        RefTap(index, w0, w1)
    }
}

private fun ref_clampInt16(x: Int): Int = x.coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())

private fun ref_verticalBlend(upper: Int, lower: Int, weight0: Int, weight1: Int): Int {
    fun highProduct(value: Int, weight: Int): Int = (ref_clampInt16(value shr 4) * weight) shr 16
    val sum = ref_clampInt16(highProduct(upper, weight0) + highProduct(lower, weight1))
    return ((sum + 2) shr 2).coerceIn(0, 255)
}
