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

/** Letterbox a BGR frame (or a region of it) into a new BGR image of the geometry's input size. */
fun letterbox(source: BgrImage, geometry: LetterboxGeometry, region: Region = Region(0, 0, source.width, source.height),
              out: BgrImage = BgrImage(geometry.inputWidth, geometry.inputHeight)): BgrImage {
    java.util.Arrays.fill(out.pixels, 114.toByte())
    val columns = columnTaps(region.width, geometry.resizedWidth)
    val rows = rowTaps(region.height, geometry.resizedHeight)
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
            out.pixels[row + i] = verticalBlend(upper[i], lower[i], tap.weight0, tap.weight1).toByte()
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
internal fun columnTaps(source: Int, destination: Int): List<ResizeTap> {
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
internal fun rowTaps(source: Int, destination: Int): List<ResizeTap> {
    val scale = source.toDouble() / destination
    return (0 until destination).map { d ->
        val (index, fraction) = sourcePosition(d, scale)
        val (w0, w1) = fixedPointWeights(fraction)
        ResizeTap(index, w0, w1)
    }
}

private fun clampInt16(x: Int): Int = x.coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())

internal fun verticalBlend(upper: Int, lower: Int, weight0: Int, weight1: Int): Int {
    fun highProduct(value: Int, weight: Int): Int = (clampInt16(value shr 4) * weight) shr 16
    val sum = clampInt16(highProduct(upper, weight0) + highProduct(lower, weight1))
    return ((sum + 2) shr 2).coerceIn(0, 255)
}
