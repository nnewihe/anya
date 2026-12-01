// NumpyCompat.kt  --  port of Anya2Engine/NumpyCompat.swift
//
// The handful of numpy behaviours the Python pipeline relies on, reproduced
// exactly. Where Kotlin's obvious equivalent differs from numpy, the numpy
// behaviour wins, because the Python pipeline is the reference.
//
// The three that matter most:
//   - Python's round() is round-half-to-even. Window sizes are computed as
//     int(round(seconds * fps)) and land on .5 at 15 Hz (0.7 s * 15 = 10.5
//     -> 10), so use `pythonRound`, never `roundToInt()`.
//   - np.fmax / np.fmin IGNORE NaN; np.maximum / np.clip PROPAGATE it.
//   - np.convolve(..., mode="same") centres an even-width window one sample
//     to the left: output i sums x[i - w/2 ... i + (w-1)/2].
package com.build2launch.anya2.engine

import kotlin.math.floor
import kotlin.math.ceil
import kotlin.math.pow

/** Python's `round(x)` for a float: halves go to the even neighbour. */
fun pythonRound(x: Double): Int {
    val floorValue = floor(x)
    val fraction = x - floorValue
    if (fraction > 0.5) return floorValue.toInt() + 1
    if (fraction < 0.5) return floorValue.toInt()
    val lower = floorValue.toInt()
    return if (lower % 2 == 0) lower else lower + 1
}

/** Python's `round(x, digits)`, for reporting fields only. */
fun pythonRound(x: Double, digits: Int): Double {
    if (!x.isFinite()) return x
    val scale = 10.0.pow(digits.toDouble())
    return pythonRound(x * scale).toDouble() / scale
}

/** `np.fmax`: NaN is ignored unless both are NaN. */
fun fmaxNaN(a: Double, b: Double): Double {
    if (a.isNaN()) return b
    if (b.isNaN()) return a
    return if (a > b) a else b
}

/** `np.fmin`: NaN is ignored unless both are NaN. */
fun fminNaN(a: Double, b: Double): Double {
    if (a.isNaN()) return b
    if (b.isNaN()) return a
    return if (a < b) a else b
}

/** `np.clip` on one value: NaN in, NaN out. */
fun clip(x: Double, low: Double, high: Double): Double {
    if (x.isNaN()) return x
    return if (x < low) low else if (x > high) high else x
}

/** `np.convolve(x, np.ones(width), mode="same")`. NaN propagates. */
fun convolveSameOnes(x: DoubleArray, width: Int): DoubleArray {
    val n = x.size
    val before = width / 2
    val after = (width - 1) / 2
    val out = DoubleArray(n)
    for (i in 0 until n) {
        var total = 0.0
        val first = maxOf(0, i - before)
        val last = minOf(n - 1, i + after)
        for (j in first..last) total += x[j]
        out[i] = total
    }
    return out
}

/** `np.convolve(x, np.ones(width) / width, mode="same")`. */
fun convolveSameMean(x: DoubleArray, width: Int): DoubleArray {
    val n = x.size
    val before = width / 2
    val after = (width - 1) / 2
    val weight = 1.0 / width.toDouble()
    val out = DoubleArray(n)
    for (i in 0 until n) {
        var total = 0.0
        val first = maxOf(0, i - before)
        val last = minOf(n - 1, i + after)
        for (j in first..last) total += x[j] * weight
        out[i] = total
    }
    return out
}

/** `np.percentile(values, q)` with numpy's default linear method. NaN-free input. */
fun percentile(values: DoubleArray, q: Double): Double {
    if (values.isEmpty()) return Double.NaN
    val sorted = values.sortedArray()
    val position = q / 100.0 * (sorted.size - 1).toDouble()
    val lowerIndex = floor(position).toInt()
    val upperIndex = ceil(position).toInt()
    val fraction = position - lowerIndex.toDouble()
    val a = sorted[lowerIndex]
    val b = sorted[upperIndex]
    // numpy's _lerp switches formula at 0.5 so ties land identically.
    return if (fraction >= 0.5) b - (b - a) * (1 - fraction) else a + (b - a) * fraction
}

fun median(values: DoubleArray): Double = percentile(values, 50.0)

fun mean(values: DoubleArray): Double {
    var total = 0.0
    for (v in values) total += v
    return total / values.size.toDouble()
}

/** The finite values, in order. */
fun finiteValues(values: DoubleArray): DoubleArray = values.filter { it.isFinite() }.toDoubleArray()
fun finiteValues(values: Iterable<Double>): DoubleArray = values.filter { it.isFinite() }.toDoubleArray()

/** A stable sort (Python's `sorted`) from a strict "comes before" predicate. */
fun <T> stableSorted(items: List<T>, inIncreasingOrder: (T, T) -> Boolean): List<T> =
    items.sortedWith { lhs, rhs ->
        when {
            inIncreasingOrder(lhs, rhs) -> -1
            inIncreasingOrder(rhs, lhs) -> 1
            else -> 0
        }
    }

/** Round to float32 precision (the stored tracks are float32). */
fun toFloat32Precision(x: Double): Double = x.toFloat().toDouble()

// Swift's free max/min on Doubles, reproduced exactly (the Swift port is
// what was proven against Python). They are NOT Math.max/min: Swift's
// `max(x, y)` is `y >= x ? y : x`, so a NaN in `y` returns `x`, and a NaN in
// `x` returns `x`. Kotlin's maxOf/minOf propagate NaN from either side.
// Use these wherever a Double might be NaN.
fun smax(x: Double, y: Double): Double = if (y >= x) y else x
fun smin(x: Double, y: Double): Double = if (y < x) y else x

// Transcendentals (exp, acos, sin, cos) go through java.lang.StrictMath, the
// fdlibm implementation: java.lang.Math may use per-device intrinsics on
// Android, and the walking trees split on float32 features, so a last-digit
// difference between phones could flip a split. StrictMath gives every
// device, and the JVM parity tests, the same digits.
