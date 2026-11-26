// Signals.kt  --  port of Anya2Engine/Signals.swift (pipeline/anya2/signals.py)
//
// Small, parameter-free maths shared by the detectors: ramps, running maxima,
// run-length decomposition, gap filling, keypoint reads. Thresholds never
// live here; each detector owns its own.
//
// TWO FAMILIES OF POSE HELPERS -- know which one you are using.
// They look alike but do NOT behave alike; swapping them changes results.
//
//   anya2's own                         used by far serve, point end
//     fillInteriorGaps        each column on its own; never fills a gap
//                             touching the first or last sample
//     keypointXY              NaN where confidence <= confFloor
//     midpointBothRequired    NaN unless BOTH points are present
//
//   the walking classifier's           used by near serve, near_end
//     fillGapsBetweenSeen     fills between samples where column 0 was seen
//     keypointXYWalking       NaN where confidence < 0.3 (walking KP_CONF)
//     midpointWithFallback    falls back to whichever point exists
//     nanSkippingMovingMean   centred moving mean that skips NaN
//     jointAngleDegrees       interior angle at the middle joint
package com.build2launch.anya2.engine

import kotlin.math.abs
import java.lang.StrictMath.acos
import kotlin.math.sqrt

/** COCO keypoint indices. */
object Keypoint {
    const val NOSE = 0
    const val LEFT_EYE = 1; const val RIGHT_EYE = 2
    const val LEFT_EAR = 3; const val RIGHT_EAR = 4
    const val LEFT_SHOULDER = 5; const val RIGHT_SHOULDER = 6
    const val LEFT_ELBOW = 7; const val RIGHT_ELBOW = 8
    const val LEFT_WRIST = 9; const val RIGHT_WRIST = 10
    const val LEFT_HIP = 11; const val RIGHT_HIP = 12
    const val LEFT_KNEE = 13; const val RIGHT_KNEE = 14
    const val LEFT_ANKLE = 15; const val RIGHT_ANKLE = 16
    const val COUNT = 17
}

/** A per-sample 2-D point track: `xs[i]`, `ys[i]`; NaN where not seen. */
class PointTrack(val xs: DoubleArray, val ys: DoubleArray) {
    constructor(missingCount: Int) :
        this(DoubleArray(missingCount) { Double.NaN }, DoubleArray(missingCount) { Double.NaN })
    val count: Int get() = xs.size
}

/**
 * A per-sample table with a fixed number of columns, row-major.
 * One player's keypoints are `columns = 51` (17 x (x, y, confidence));
 * one player's boxes are `columns = 4` (x1, y1, x2, y2).
 */
class SampleTable(val rows: Int, val columns: Int, val values: DoubleArray) {
    init { require(values.size == rows * columns) }
    operator fun get(row: Int, column: Int): Double = values[row * columns + column]
    operator fun set(row: Int, column: Int, value: Double) { values[row * columns + column] = value }
    fun column(c: Int): DoubleArray = DoubleArray(rows) { this[it, c] }
    fun copy(): SampleTable = SampleTable(rows, columns, values.copyOf())
}

// ---- Scores and windows

/** Linear 0 -> 1 as x goes from `low` to `high` (either order), clipped. NaN in, NaN out. */
fun ramp(x: Double, low: Double, high: Double): Double = clip((x - low) / (high - low), 0.0, 1.0)

fun ramp(xs: DoubleArray, low: Double, high: Double): DoubleArray =
    DoubleArray(xs.size) { ramp(xs[it], low, high) }

/**
 * Centred running max over `width` samples; NaN is ignored (acts as -inf).
 * Near the ends the window just gets shorter.
 * See NOTES: "The trophy is a phase, not an instant".
 */
fun runningMax(x: DoubleArray, width: Int): DoubleArray {
    if (width <= 1) return x
    val reach = width / 2
    val n = x.size
    val out = x.copyOf()
    for (i in 0 until n) {
        var best = x[i]
        for (j in maxOf(0, i - reach)..minOf(n - 1, i + reach)) best = fmaxNaN(best, x[j])
        out[i] = best
    }
    return out
}

/** A [start, stop) index range. */
data class IndexRun(val start: Int, val stop: Int)

/** The [start, stop) index ranges where `mask` is true. */
fun trueRuns(mask: BooleanArray): List<IndexRun> {
    val runs = ArrayList<IndexRun>()
    var i = 0
    while (i < mask.size) {
        if (!mask[i]) { i += 1; continue }
        val start = i
        while (i < mask.size && mask[i]) i += 1
        runs.add(IndexRun(start, i))
    }
    return runs
}

/**
 * Thin events so no two kept events are within `gap` seconds of each other.
 * `strongest`: keep the highest-`p` member of each cluster (ties: earliest).
 * Otherwise keep the EARLIEST member.
 */
fun <T> keepOnePerWindow(
    events: List<T>, gap: Double, strongest: Boolean = true,
    time: (T) -> Double, score: (T) -> Double,
): List<T> {
    if (strongest) {
        val byStrength = stableSorted(events) { a, b ->
            if (score(a) != score(b)) score(a) > score(b) else time(a) < time(b)
        }
        val kept = ArrayList<T>()
        for (event in byStrength) {
            if (kept.all { abs(time(event) - time(it)) >= gap }) kept.add(event)
        }
        return stableSorted(kept) { a, b -> time(a) < time(b) }
    }
    val kept = ArrayList<T>()
    for (event in stableSorted(events) { a, b -> time(a) < time(b) }) {
        val last = kept.lastOrNull()
        if (last != null && time(event) - time(last) < gap) continue
        kept.add(event)
    }
    return kept
}

/** Centred moving mean that ignores NaN; NaN only where the whole window is NaN (walking _movmean). */
fun nanSkippingMovingMean(x: DoubleArray, width: Int): DoubleArray {
    if (width <= 1) return x
    val total = convolveSameOnes(DoubleArray(x.size) { if (x[it].isFinite()) x[it] else 0.0 }, width)
    val count = convolveSameOnes(DoubleArray(x.size) { if (x[it].isFinite()) 1.0 else 0.0 }, width)
    return DoubleArray(x.size) { if (count[it] > 0) total[it] / smax(count[it], 1e-9) else Double.NaN }
}

/** True from the first sample at or above `enterAt` until a sample drops below `leaveAt`. */
fun hysteresis(x: DoubleArray, enterAt: Double, leaveAt: Double): BooleanArray {
    var on = false
    return BooleanArray(x.size) { i ->
        on = if (on) x[i] >= leaveAt else x[i] >= enterAt
        on
    }
}

/** Speed of a point track in units per second; element 0 is NaN. */
fun frameToFrameSpeed(points: PointTrack, fps: Double): DoubleArray {
    val speed = DoubleArray(points.count) { Double.NaN }
    for (i in 1 until maxOf(points.count, 1)) {
        val dx = points.xs[i] - points.xs[i - 1]
        val dy = points.ys[i] - points.ys[i - 1]
        speed[i] = sqrt(dx * dx + dy * dy) * fps
    }
    return speed
}

/** How fast a joint moves RELATIVE TO THE HIP, in body heights per second. */
fun limbSpeedRelativeToHip(limb: PointTrack, hip: PointTrack, bodyHeightPx: DoubleArray, fps: Double): DoubleArray {
    val relative = PointTrack(
        DoubleArray(limb.count) { (limb.xs[it] - hip.xs[it]) / bodyHeightPx[it] },
        DoubleArray(limb.count) { (limb.ys[it] - hip.ys[it]) / bodyHeightPx[it] })
    return frameToFrameSpeed(relative, fps)
}

/** How fast a player's box moves, in body heights per second, on bottom-centre x and bottom y. */
fun boxTravelSpeed(boxes: SampleTable, bodyHeightPx: DoubleArray, fps: Double): DoubleArray {
    val speed = DoubleArray(boxes.rows) { Double.NaN }
    for (i in 1 until maxOf(boxes.rows, 1)) {
        val dx = 0.5 * (boxes[i, 0] + boxes[i, 2]) - 0.5 * (boxes[i - 1, 0] + boxes[i - 1, 2])
        val dy = boxes[i, 3] - boxes[i - 1, 3]
        speed[i] = sqrt(dx * dx + dy * dy) / bodyHeightPx[i] * fps
    }
    return speed
}

/** Box heights (y2 - y1) of a box table. */
fun boxHeights(boxes: SampleTable): DoubleArray = DoubleArray(boxes.rows) { boxes[it, 3] - boxes[it, 1] }

// ---- anya2's own pose helpers

/**
 * Linearly fill runs of NaN no longer than `maxGap` samples, each column on
 * its own. Gaps touching the first or last sample, and longer gaps, are left alone.
 */
fun fillInteriorGaps(table: SampleTable, maxGap: Int): SampleTable {
    val out = table.copy()
    val n = table.rows
    for (c in 0 until table.columns) {
        val seen = BooleanArray(n) { table[it, c].isFinite() }
        if (seen.count { it } < 2) continue
        for (run in trueRuns(BooleanArray(n) { !seen[it] })) {
            if (!(run.stop - run.start <= maxGap && run.start > 0 && run.stop < n)) continue
            // np.interp between the two seen neighbours.
            val x0 = (run.start - 1).toDouble()
            val x1 = run.stop.toDouble()
            val y0 = table[run.start - 1, c]
            val y1 = table[run.stop, c]
            val slope = (y1 - y0) / (x1 - x0)
            for (i in run.start until run.stop) out[i, c] = slope * (i.toDouble() - x0) + y0
        }
    }
    return out
}

/** Image position of keypoint `index`; NaN where confidence <= `confFloor`. */
fun keypointXY(keypoints: SampleTable, index: Int, confFloor: Double = 0.0): PointTrack {
    val out = PointTrack(keypoints.rows)
    for (i in 0 until keypoints.rows) {
        if (keypoints[i, index * 3 + 2] <= confFloor) continue
        out.xs[i] = keypoints[i, index * 3]
        out.ys[i] = keypoints[i, index * 3 + 1]
    }
    return out
}

/** Midpoint of two tracks; NaN wherever either is missing. */
fun midpointBothRequired(a: PointTrack, b: PointTrack): PointTrack =
    PointTrack(DoubleArray(a.count) { 0.5 * (a.xs[it] + b.xs[it]) },
               DoubleArray(a.count) { 0.5 * (a.ys[it] + b.ys[it]) })

// ---- The walking classifier's pose helpers (walking/features.py)

/** The walking classifier's keypoint confidence floor (walking.features.KP_CONF). */
const val WALKING_KP_CONF = 0.3

/** Fill gaps of at most `maxGap` samples between rows where COLUMN 0 was seen (walking._interp_gaps). */
fun fillGapsBetweenSeen(table: SampleTable, maxGap: Int): SampleTable {
    val out = table.copy()
    val seenRows = (0 until table.rows).filter { !table[it, 0].isNaN() }
    if (seenRows.size < 2) return out
    for (k in 0 until seenRows.size - 1) {
        val a = seenRows[k]
        val b = seenRows[k + 1]
        val gap = b - a - 1
        if (!(gap > 0 && gap <= maxGap)) continue
        for (c in 0 until table.columns) {
            val ya = table[a, c]
            val yb = table[b, c]
            val slope = (yb - ya) / (b - a).toDouble()
            for (i in (a + 1) until b) out[i, c] = slope * (i - a).toDouble() + ya
        }
    }
    return out
}

/** Keypoint position, NaN where confidence < 0.3 -- strictly below (walking._kp_xy). */
fun keypointXYWalking(keypoints: SampleTable, index: Int): PointTrack {
    val out = PointTrack(keypoints.rows)
    for (i in 0 until keypoints.rows) {
        if (keypoints[i, index * 3 + 2] < WALKING_KP_CONF) continue
        out.xs[i] = keypoints[i, index * 3]
        out.ys[i] = keypoints[i, index * 3 + 1]
    }
    return out
}

/** Midpoint that falls back to whichever point exists, judged on x (walking._mid). */
fun midpointWithFallback(a: PointTrack, b: PointTrack): PointTrack {
    val out = midpointBothRequired(a, b)
    for (i in 0 until out.count) {
        if (!out.xs[i].isNaN()) continue
        if (!a.xs[i].isNaN()) { out.xs[i] = a.xs[i]; out.ys[i] = a.ys[i] }
        else if (!b.xs[i].isNaN()) { out.xs[i] = b.xs[i]; out.ys[i] = b.ys[i] }
    }
    return out
}

/** Interior angle at `middle` of the chain a-middle-c, degrees; NaN if any point is missing (walking._angle). */
fun jointAngleDegrees(a: PointTrack, middle: PointTrack, c: PointTrack): DoubleArray =
    DoubleArray(a.count) { i ->
        val v1x = a.xs[i] - middle.xs[i]; val v1y = a.ys[i] - middle.ys[i]
        val v2x = c.xs[i] - middle.xs[i]; val v2y = c.ys[i] - middle.ys[i]
        val norms = sqrt(v1x * v1x + v1y * v1y) * sqrt(v2x * v2x + v2y * v2y)
        val cosine = clip((v1x * v2x + v1y * v2y) / smax(norms, 1e-9), -1.0, 1.0)
        if (cosine.isNaN()) Double.NaN else acos(cosine) * 180 / Math.PI
    }

/** Element-wise `np.nanmean` of two arrays: NaN only where both are NaN. */
fun nanMeanOfTwo(a: DoubleArray, b: DoubleArray): DoubleArray =
    DoubleArray(a.size) { i ->
        val x = a[i]; val y = b[i]
        when {
            x.isFinite() && y.isFinite() -> (x + y) / 2
            x.isFinite() -> x
            y.isFinite() -> y
            else -> Double.NaN
        }
    }

/** Distance between two point tracks divided by a per-sample scale; NaN propagates. */
fun distance(a: PointTrack, b: PointTrack, over: DoubleArray): DoubleArray =
    DoubleArray(a.count) { i ->
        val dx = a.xs[i] - b.xs[i]; val dy = a.ys[i] - b.ys[i]
        sqrt(dx * dx + dy * dy) / over[i]
    }
