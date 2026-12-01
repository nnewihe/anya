// UltralyticsLetterbox.kt  --  port of Anya2Perception/UltralyticsLetterbox.swift
//
// Fit a frame into the pose model's input exactly as Ultralytics' predict does
// for a .pt model (LetterBox with auto=True), which is what perceive.py runs:
//   - scale by gain = min(imgsz / height, imgsz / width) -- up or down
//   - pad only to the next multiple of 32 (a 4:1 far band becomes 960 x ~256)
//   - split odd padding the way Ultralytics does: round(d - 0.1) before
//   - fill the padding with grey 114
// and resize with cv2.resize(INTER_LINEAR), reproduced bit for bit (below).
package com.build2launch.anya2.perception

import com.build2launch.anya2.engine.Point2
import com.build2launch.anya2.engine.clip
import com.build2launch.anya2.engine.pythonRound
import kotlin.math.floor

data class LetterboxGeometry(val sourceWidth: Int, val sourceHeight: Int, val imageSize: Int) {
    val gain: Double = minOf(imageSize.toDouble() / sourceHeight, imageSize.toDouble() / sourceWidth)
    val resizedWidth: Int = pythonRound(sourceWidth * gain)
    val resizedHeight: Int = pythonRound(sourceHeight * gain)
    private val padX = ((imageSize - resizedWidth) % 32).toDouble() / 2
    private val padY = ((imageSize - resizedHeight) % 32).toDouble() / 2
    val padLeft: Int = pythonRound(padX - 0.1)
    val padTop: Int = pythonRound(padY - 0.1)
    val inputWidth: Int = resizedWidth + padLeft + pythonRound(padX + 0.1)
    val inputHeight: Int = resizedHeight + padTop + pythonRound(padY + 0.1)

    /** Model-input pixels back to source pixels, clipped to the source frame (Ultralytics' scale_boxes). */
    fun toSource(x: Double, y: Double): Point2 =
        Point2(clip((x - padLeft) / gain, 0.0, sourceWidth.toDouble()), clip((y - padTop) / gain, 0.0, sourceHeight.toDouble()))
}

/** A region of a frame, in pixels. */
data class Region(val x: Int, val y: Int, val width: Int, val height: Int)

/**
 * Letterbox a BGR frame (or a region of it) into a new BGR image of the geometry's input size.
 * Hot: it runs twice per pose sample. So the taps are computed once per size,
 * and a source row's horizontal pass is kept for the next output row that
 * reads it (downscaling 1.5x, each source row feeds one or two output rows),
 * as OpenCV's own ring of rows does. Same arithmetic, same bytes.
 */
fun letterbox(source: BgrImage, geometry: LetterboxGeometry, region: Region = Region(0, 0, source.width, source.height),
              out: BgrImage = BgrImage(geometry.inputWidth, geometry.inputHeight)): BgrImage {
    java.util.Arrays.fill(out.pixels, 114.toByte())
    val width = geometry.resizedWidth
    val columns = PackedTaps.columns(region.width, width)
    val rows = PackedTaps.rows(region.height, geometry.resizedHeight)
    val src = source.pixels
    val sourceStride = source.width * 3
    val buffers = arrayOf(IntArray(width * 3), IntArray(width * 3))
    val holds = intArrayOf(Int.MIN_VALUE, Int.MIN_VALUE)          // which source row each buffer holds

    /** The horizontal pass of one source row (clamped into the region). */
    fun horizontal(sourceRow: Int, into: IntArray) {
        val line = (region.y + sourceRow) * sourceStride + region.x * 3
        val index = columns.index
        val next = columns.next
        val w0 = columns.weight0
        val w1 = columns.weight1
        var o = 0
        for (x in 0 until width) {
            val a = line + index[x] * 3
            val b = line + next[x] * 3
            val p = w0[x]
            val q = w1[x]
            into[o] = (src[a].toInt() and 0xFF) * p + (src[b].toInt() and 0xFF) * q
            into[o + 1] = (src[a + 1].toInt() and 0xFF) * p + (src[b + 1].toInt() and 0xFF) * q
            into[o + 2] = (src[a + 2].toInt() and 0xFF) * p + (src[b + 2].toInt() and 0xFF) * q
            o += 3
        }
    }
    fun slotOf(row: Int) = if (holds[0] == row) 0 else if (holds[1] == row) 1 else -1

    val pixels = out.pixels
    val outStride = geometry.inputWidth * 3
    val last = region.height - 1
    for (y in 0 until rows.size) {
        val r0 = rows.index[y].coerceIn(0, last)
        val r1 = (rows.index[y] + 1).coerceIn(0, last)
        var s0 = slotOf(r0)
        if (s0 < 0) { s0 = if (holds[0] == r1) 1 else 0; horizontal(r0, buffers[s0]); holds[s0] = r0 }
        var s1 = slotOf(r1)
        if (s1 < 0) { s1 = 1 - s0; horizontal(r1, buffers[s1]); holds[s1] = r1 }
        val upper = buffers[s0]
        val lower = buffers[s1]
        val w0 = rows.weight0[y]
        val w1 = rows.weight1[y]
        val row = (y + geometry.padTop) * outStride + geometry.padLeft * 3
        for (i in 0 until width * 3) pixels[row + i] = verticalBlend(upper[i], lower[i], w0, w1).toByte()
    }
    return out
}

/** Taps as flat arrays, cached by their size (a match uses two). */
private class PackedTaps(val index: IntArray, val next: IntArray, val weight0: IntArray, val weight1: IntArray) {
    val size get() = index.size

    companion object {
        private val cache = java.util.concurrent.ConcurrentHashMap<List<Int>, PackedTaps>()

        /** `next` is the second column read: min(index + 1, last column). */
        fun columns(source: Int, destination: Int) =
            cache.getOrPut(listOf(0, source, destination)) { of(columnTaps(source, destination), source - 1) }

        /** `next` is index + 1, clamped at use (rows clamp reads, not weights). */
        fun rows(source: Int, destination: Int) =
            cache.getOrPut(listOf(1, source, destination)) { of(rowTaps(source, destination), -1) }

        private fun of(taps: List<ResizeTap>, clampNextTo: Int): PackedTaps = PackedTaps(
            IntArray(taps.size) { taps[it].index },
            IntArray(taps.size) { if (clampNextTo >= 0) minOf(taps[it].index + 1, clampNextTo) else taps[it].index + 1 },
            IntArray(taps.size) { taps[it].weight0 },
            IntArray(taps.size) { taps[it].weight1 },
        )
    }
}

// ---- cv2.resize(INTER_LINEAR) on 8-bit images, bit for bit
//
// Bit for bit, not just bilinear: the far player is small and borderline, and
// a +-1 grey-level difference in the input moved a far confidence by 0.02 and
// a keypoint by 9 px. OpenCV's 8-bit path is fixed point: weights rounded to
// 1/2048, the horizontal pass sums in ints, and the vertical pass
// (VResizeLinearVec_32s8u) shifts by 4, keeps the high 16 bits of each
// product, adds with int16 saturation and rounds off the last 2 bits.

internal class ResizeTap(val index: Int, val weight0: Int, val weight1: Int)

/** Where destination coordinate d samples the source, in OpenCV's float32 arithmetic. */
private fun sourcePosition(d: Int, scale: Double): Pair<Int, Float> {
    val f = ((d + 0.5) * scale - 0.5).toFloat()
    val index = floor(f).toInt()
    return Pair(index, f - index.toFloat())
}

private fun fixedPointWeights(fraction: Float): Pair<Int, Int> =
    Pair(Math.rint(((1f - fraction) * 2048f).toDouble()).toInt(), Math.rint((fraction * 2048f).toDouble()).toInt())

/** Columns: before the first pixel all weight goes on pixel 0, past the last all weight on the last. */
private fun columnTaps(source: Int, destination: Int): List<ResizeTap> {
    val scale = source.toDouble() / destination
    return (0 until destination).map { d ->
        var (index, fraction) = sourcePosition(d, scale)
        if (index < 0) { fraction = 0f; index = 0 }
        if (index + 1 >= source) { fraction = 0f; index = source - 1 }
        val (w0, w1) = fixedPointWeights(fraction)
        ResizeTap(index, w0, w1)
    }
}

/**
 * Rows are NOT clamped like columns: OpenCV keeps the computed weights and
 * only clamps which source rows it reads. The two weights can then sum to
 * 2047 or 2049, and that shows in the output.
 */
private fun rowTaps(source: Int, destination: Int): List<ResizeTap> {
    val scale = source.toDouble() / destination
    return (0 until destination).map { d ->
        val (index, fraction) = sourcePosition(d, scale)
        val (w0, w1) = fixedPointWeights(fraction)
        ResizeTap(index, w0, w1)
    }
}

private fun clampInt16(x: Int): Int = x.coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())

@Suppress("NOTHING_TO_INLINE")
internal inline fun verticalBlend(upper: Int, lower: Int, weight0: Int, weight1: Int): Int {
    val sum = clampInt16(((clampInt16(upper shr 4) * weight0) shr 16) + ((clampInt16(lower shr 4) * weight1) shr 16))
    return ((sum + 2) shr 2).coerceIn(0, 255)
}
