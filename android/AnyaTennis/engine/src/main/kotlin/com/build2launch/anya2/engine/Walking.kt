// Walking.kt  --  port of Anya2Engine/Walking.swift (walking/features.py + walking/predict.py)
//
// The near-player walking classifier: per-frame signals, multi-scale window
// features, and the gradient-boosted trees (walking_model.json, exported by
// ios/AnyaTennis/tools/export_walking_model.py and shared with iOS).
//
// Only the walking PROBABILITY is ported: point_end reads `prob`; the
// post-processed walking mask is never used downstream.
//
// Gaps up to 0.5 s are filled; longer runs stay NaN and flow through to the
// features as NaN, which the trees handle natively.
package com.build2launch.anya2.engine

import java.lang.StrictMath
import kotlin.math.abs
import kotlin.math.sqrt
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

object WalkingFeatureRules {
    const val MAX_GAP_S = 0.5                                  // fill detection gaps no longer than this
    val WINDOWS_S = doubleArrayOf(0.5, 1.0, 2.0, 4.0, 8.0)     // the window scales, seconds
    const val CADENCE_LOW = 0.7                                // Hz: walking through sprinting step rates
    const val CADENCE_HIGH = 4.0
    const val SPEED_SMOOTH_S = 0.25                            // smoothing before differentiating position
}

/** The per-frame quantities the window features and near_end read. */
class WalkingFrameSignals(
    val courtX: DoubleArray, val courtY: DoubleArray,         // feet position, metres
    val smoothedX: DoubleArray, val smoothedY: DoubleArray,   // cx_s, cy_s
    val velocityX: DoubleArray, val velocityY: DoubleArray,
    val speed: DoubleArray,                                    // m/s, also near_end's "feet quiet" input
    val acceleration: DoubleArray,
    val ankleSeparation: DoubleArray,                          // body heights
    val ankleVerticalGap: DoubleArray,                         // ank_dy
    val hipAboveAnkle: DoubleArray,                            // crouch depth
    val kneeAngle: DoubleArray,
    val wristSpeedRelativeToHip: DoubleArray,
    val ankleSpeedRelativeToHip: DoubleArray,
    val valid: DoubleArray,                                    // 1 where the feet were placed on court
    val onCourt: DoubleArray,
)

private fun zipMax(a: DoubleArray, b: DoubleArray) = DoubleArray(minOf(a.size, b.size)) { fmaxNaN(a[it], b[it]) }

/** walking.features.frame_signals. `homography` is the FIXED calibration homography. */
fun walkingFrameSignals(keypointsIn: SampleTable, boxesIn: SampleTable, homography: Homography,
                        fps: Double, onCourt: DoubleArray?): WalkingFrameSignals {
    val n = keypointsIn.rows
    val maxGap = (WalkingFeatureRules.MAX_GAP_S * fps).toInt()
    val keypoints = fillGapsBetweenSeen(keypointsIn, maxGap)
    val boxes = fillGapsBetweenSeen(boxesIn, maxGap)
    val bodyHeight = boxHeights(boxes).let { h -> DoubleArray(h.size) { if (h[it] > 1) h[it] else Double.NaN } }

    val leftAnkle = keypointXYWalking(keypoints, Keypoint.LEFT_ANKLE)
    val rightAnkle = keypointXYWalking(keypoints, Keypoint.RIGHT_ANKLE)
    val leftHip = keypointXYWalking(keypoints, Keypoint.LEFT_HIP)
    val rightHip = keypointXYWalking(keypoints, Keypoint.RIGHT_HIP)
    val leftKnee = keypointXYWalking(keypoints, Keypoint.LEFT_KNEE)
    val rightKnee = keypointXYWalking(keypoints, Keypoint.RIGHT_KNEE)
    val leftWrist = keypointXYWalking(keypoints, Keypoint.LEFT_WRIST)
    val rightWrist = keypointXYWalking(keypoints, Keypoint.RIGHT_WRIST)

    // Feet: the ankle midpoint, falling back to the box's bottom-centre.
    val feet = midpointWithFallback(leftAnkle, rightAnkle)
    for (i in 0 until n) {
        if (!feet.xs[i].isNaN()) continue
        feet.xs[i] = 0.5 * (boxes[i, 0] + boxes[i, 2])
        feet.ys[i] = boxes[i, 3]
    }
    val courtX = DoubleArray(n) { Double.NaN }
    val courtY = DoubleArray(n) { Double.NaN }
    for (i in 0 until n) {
        if (!(feet.xs[i].isFinite() && feet.ys[i].isFinite())) continue
        val p = homography.apply(feet.xs[i], feet.ys[i])
        courtX[i] = p.x; courtY[i] = p.y
    }
    val hip = midpointWithFallback(leftHip, rightHip)

    val width = maxOf(1, pythonRound(WalkingFeatureRules.SPEED_SMOOTH_S * fps))
    val smoothedX = nanSkippingMovingMean(courtX, width)
    val smoothedY = nanSkippingMovingMean(courtY, width)
    val velocityX = DoubleArray(n) { Double.NaN }
    val velocityY = DoubleArray(n) { Double.NaN }
    for (i in 1 until maxOf(n, 1)) {
        velocityX[i] = (smoothedX[i] - smoothedX[i - 1]) * fps
        velocityY[i] = (smoothedY[i] - smoothedY[i - 1]) * fps
    }
    val speed = DoubleArray(n) { sqrt(velocityX[it] * velocityX[it] + velocityY[it] * velocityY[it]) }
    val acceleration = DoubleArray(n) { Double.NaN }
    for (i in 1 until maxOf(n, 1)) acceleration[i] = abs(speed[i] - speed[i - 1]) * fps

    return WalkingFrameSignals(
        courtX, courtY, smoothedX, smoothedY, velocityX, velocityY, speed, acceleration,
        ankleSeparation = distance(leftAnkle, rightAnkle, bodyHeight),
        ankleVerticalGap = DoubleArray(n) { abs(leftAnkle.ys[it] - rightAnkle.ys[it]) / bodyHeight[it] },
        hipAboveAnkle = DoubleArray(n) { (feet.ys[it] - hip.ys[it]) / bodyHeight[it] },
        kneeAngle = nanMeanOfTwo(jointAngleDegrees(leftHip, leftKnee, leftAnkle), jointAngleDegrees(rightHip, rightKnee, rightAnkle)),
        wristSpeedRelativeToHip = zipMax(limbSpeedRelativeToHip(leftWrist, hip, bodyHeight, fps),
                                         limbSpeedRelativeToHip(rightWrist, hip, bodyHeight, fps)),
        ankleSpeedRelativeToHip = zipMax(limbSpeedRelativeToHip(leftAnkle, hip, bodyHeight, fps),
                                         limbSpeedRelativeToHip(rightAnkle, hip, bodyHeight, fps)),
        valid = DoubleArray(n) { if (courtX[it].isFinite()) 1.0 else 0.0 },
        onCourt = onCourt ?: DoubleArray(n) { Double.NaN })
}

private val STAT_SUFFIXES = listOf("mean", "std", "p10", "p50", "p90", "max")

/** Mean, population std, p10/p50/p90 and max of the finite values in [first, last). */
private fun statistics(x: DoubleArray, first: Int, last: Int, absolute: Boolean): DoubleArray {
    val list = ArrayList<Double>(last - first)
    for (i in first until last) if (x[i].isFinite()) list.add(if (absolute) abs(x[i]) else x[i])
    if (list.isEmpty()) return DoubleArray(6) { Double.NaN }
    val values = list.toDoubleArray()
    val average = mean(values)
    var squares = 0.0
    for (v in values) squares += (v - average) * (v - average)
    return doubleArrayOf(average, sqrt(squares / values.size.toDouble()),
        percentile(values, 10.0), percentile(values, 50.0), percentile(values, 90.0), values.max())
}

/**
 * walking.features._spectrum: (dominant in-band frequency, its share of
 * in-band power, in-band power per sample). numpy zero-pads the rfft to
 * max(64, length); only in-band bins are ever read, so only those are
 * computed, as a direct DFT.
 */
private fun cadenceSpectrum(signal: DoubleArray, first: Int, last: Int, fps: Double): DoubleArray {
    val list = ArrayList<Double>()
    for (i in first until last) if (signal[i].isFinite()) list.add(signal[i])
    val s = list.toDoubleArray()
    val length = s.size
    if (length < 8) return doubleArrayOf(Double.NaN, Double.NaN, Double.NaN)
    val average = mean(s)
    for (i in 0 until length) s[i] -= average
    var sumSquares = 0.0
    for (v in s) sumSquares += v * v
    val std = sqrt(sumSquares / length.toDouble())
    if (!(std >= 1e-6)) return doubleArrayOf(Double.NaN, Double.NaN, 0.0)
    for (i in 0 until length) s[i] *= 0.5 - 0.5 * StrictMath.cos(2 * Math.PI * i.toDouble() / (length - 1).toDouble())  // np.hanning
    val fftLength = maxOf(64, length)
    val powers = ArrayList<Double>()
    val frequencies = ArrayList<Double>()
    for (k in 0..(fftLength / 2)) {
        val frequency = k.toDouble() * fps / fftLength.toDouble()
        if (!(frequency >= WalkingFeatureRules.CADENCE_LOW && frequency <= WalkingFeatureRules.CADENCE_HIGH)) continue
        var real = 0.0
        var imaginary = 0.0
        for (t in 0 until length) {
            val angle = -2 * Math.PI * k.toDouble() * t.toDouble() / fftLength.toDouble()
            real += s[t] * StrictMath.cos(angle)
            imaginary += s[t] * StrictMath.sin(angle)
        }
        powers.add(real * real + imaginary * imaginary)
        frequencies.add(frequency)
    }
    var total = 0.0
    for (p in powers) total += p
    if (powers.isEmpty() || !(total > 0)) return doubleArrayOf(Double.NaN, Double.NaN, 0.0)
    var strongest = 0
    for (i in 1 until powers.size) if (powers[i] > powers[strongest]) strongest = i   // first maximum
    return doubleArrayOf(frequencies[strongest], powers[strongest] / total, total / length.toDouble())
}

/** "w0.5", "w1", ... as Python's f"w{w:g}". */
private fun windowName(seconds: Double): String =
    if (seconds == Math.rint(seconds)) "w${seconds.toInt()}" else "w$seconds"

/**
 * walking.features.window_features at the samples in `indices`. Rows are
 * float32, as Python returns them -- the tree thresholds were learned on float32.
 * Returns the rows and the feature names, in Python's order.
 */
fun walkingWindowFeatures(signals: WalkingFrameSignals, fps: Double, indices: IntArray): Pair<List<FloatArray>, List<String>> {
    val n = signals.speed.size
    val halfWidths = WalkingFeatureRules.WINDOWS_S.map { pythonRound(it * fps / 2) }
    val names = ArrayList<String>()
    val rows = ArrayList<FloatArray>(indices.size)
    val statSignals = listOf(
        Triple(signals.speed, "speed", false), Triple(signals.velocityX, "vx", true),
        Triple(signals.velocityY, "vy", true), Triple(signals.acceleration, "acc", false),
        Triple(signals.ankleSeparation, "anksep", false), Triple(signals.kneeAngle, "knee", false),
        Triple(signals.wristSpeedRelativeToHip, "wrirel", false), Triple(signals.ankleSpeedRelativeToHip, "ankrel", false),
        Triple(signals.hipAboveAnkle, "hipank", false))
    val cadenceSignals = listOf(
        Pair(signals.ankleSeparation, "anksep"), Pair(signals.ankleVerticalGap, "ankdy"), Pair(signals.hipAboveAnkle, "hipbob"))
    val prefixes = WalkingFeatureRules.WINDOWS_S.map { windowName(it) }
    for (t in indices) {
        // Python builds a dict in this exact insertion order; the values list
        // follows the same order, so names are only recorded once.
        val values = ArrayList<Double>(400)
        val recordNames = names.isEmpty()
        fun set(name: () -> String, value: Double) {
            if (recordNames) names.add(name())
            values.add(value)
        }
        set({ "court_x" }, signals.courtX[t])
        set({ "court_y" }, signals.courtY[t])
        for ((windowIndex, seconds) in WalkingFeatureRules.WINDOWS_S.withIndex()) {
            val half = halfWidths[windowIndex]
            val first = maxOf(0, t - half)
            val last = minOf(n, t + half + 1)
            val duration = (last - first).toDouble() / fps
            val p = prefixes[windowIndex]
            for ((x, name, absolute) in statSignals) {
                val stats = statistics(x, first, last, absolute)
                for ((k, suffix) in STAT_SUFFIXES.withIndex()) set({ "${p}_${name}_$suffix" }, stats[k])
            }

            val xs = ArrayList<Double>()
            val ys = ArrayList<Double>()
            for (i in first until last) {
                if (signals.smoothedX[i].isFinite() && signals.smoothedY[i].isFinite()) {
                    xs.add(signals.smoothedX[i]); ys.add(signals.smoothedY[i])
                }
            }
            if (xs.size >= 2) {
                val dxNet = xs.last() - xs.first()
                val dyNet = ys.last() - ys.first()
                val net = sqrt(dxNet * dxNet + dyNet * dyNet)
                var path = 0.0
                for (i in 1 until xs.size) {
                    val dx = xs[i] - xs[i - 1]
                    val dy = ys[i] - ys[i - 1]
                    path += sqrt(dx * dx + dy * dy)
                }
                set({ "${p}_net_disp" }, net)
                set({ "${p}_net_speed" }, net / duration)
                set({ "${p}_path_speed" }, path / duration)
                set({ "${p}_straightness" }, net / smax(path, 1e-6))
                set({ "${p}_range_x" }, xs.max() - xs.min())
                set({ "${p}_range_y" }, ys.max() - ys.min())
                set({ "${p}_dy_signed" }, (ys.last() - ys.first()) / duration)
                set({ "${p}_dx_abs" }, abs(xs.last() - xs.first()) / duration)
            } else {
                for (name in listOf("net_disp", "net_speed", "path_speed", "straightness", "range_x", "range_y", "dy_signed", "dx_abs")) {
                    set({ "${p}_$name" }, Double.NaN)
                }
            }

            var count = 0; var slow = 0; var walkband = 0; var fast = 0
            for (i in first until last) {
                val v = signals.speed[i]
                if (!v.isFinite()) continue
                count += 1
                if (v < 0.4) slow += 1
                if (v >= 0.4 && v < 2.5) walkband += 1
                if (v >= 2.5) fast += 1
            }
            if (count == 0) {
                set({ "${p}_frac_slow" }, Double.NaN); set({ "${p}_frac_walkband" }, Double.NaN); set({ "${p}_frac_fast" }, Double.NaN)
            } else {
                set({ "${p}_frac_slow" }, slow.toDouble() / count)
                set({ "${p}_frac_walkband" }, walkband.toDouble() / count)
                set({ "${p}_frac_fast" }, fast.toDouble() / count)
            }
            val valid = finiteValues(signals.valid.copyOfRange(first, last))
            set({ "${p}_valid" }, if (valid.isEmpty()) Double.NaN else mean(valid))
            val onCourt = finiteValues(signals.onCourt.copyOfRange(first, last))
            set({ "${p}_on_court" }, if (onCourt.isEmpty()) Double.NaN else mean(onCourt))

            if (seconds >= 1) {
                for ((signal, tag) in cadenceSignals) {
                    val spectrum = cadenceSpectrum(signal, first, last, fps)
                    set({ "${p}_${tag}_freq" }, spectrum[0])
                    set({ "${p}_${tag}_share" }, spectrum[1])
                    set({ "${p}_${tag}_power" }, spectrum[2])
                }
            }
        }
        rows.add(FloatArray(values.size) { values[it].toFloat() })
    }
    return Pair(rows, names)
}

/** The walking classifier's gradient-boosted trees, evaluated from JSON. */
@Serializable
class WalkingModel(
    val feature_names: List<String>,
    val post_stride: Int,
    val baseline: Double,
    private val trees: List<Tree>,
) {
    @Serializable
    class Tree(
        val is_leaf: IntArray,
        val feature: IntArray,
        val threshold: DoubleArray,
        val missing_go_left: IntArray,
        val left: IntArray,
        val right: IntArray,
        val value: DoubleArray,
    ) {
        /** `x <= threshold` goes left, NaN follows the split's missing-value direction (sklearn's raw-feature predict). */
        fun leafValue(features: FloatArray): Double {
            var node = 0
            while (is_leaf[node] == 0) {
                val x = features[feature[node]].toDouble()
                node = if (x.isNaN()) {
                    if (missing_go_left[node] != 0) left[node] else right[node]
                } else {
                    if (x <= threshold[node]) left[node] else right[node]
                }
            }
            return value[node]
        }
    }

    companion object {
        private val json = Json { ignoreUnknownKeys = true }

        fun decode(text: String): WalkingModel = json.decodeFromString(serializer(), text)

        /** The model shipped with the engine (shared with iOS through a Gradle resource dir). */
        fun bundled(): WalkingModel {
            val stream = WalkingModel::class.java.classLoader.getResourceAsStream("walking_model.json")
                ?: error("walking_model.json is missing from the engine's resources")
            return decode(stream.bufferedReader().use { it.readText() })
        }
    }

    fun walkingProbability(features: FloatArray): Double {
        var raw = baseline
        for (tree in trees) raw += tree.leafValue(features)
        return 1 / (1 + StrictMath.exp(-raw))
    }
}

/**
 * walking.predict.predict_video's probability trace for one near-player track.
 * `poseStride` is the pose pass's stride in SOURCE frames; the model's post
 * stride is in source frames too, so the decision stride is their ratio.
 */
fun walkingProbability(model: WalkingModel, signals: WalkingFrameSignals, fps: Double, poseStride: Int): DoubleArray {
    val n = signals.speed.size
    val stride = maxOf(1, pythonRound(model.post_stride.toDouble() / poseStride.toDouble()))
    val indices = (0 until n step stride).toList().toIntArray()
    val (rows, names) = walkingWindowFeatures(signals, fps, indices)
    check(rows.isEmpty() || names == model.feature_names) { "walking feature layout changed since the model was trained" }
    val probability = DoubleArray(n)
    for ((k, row) in rows.withIndex()) {
        val t = indices[k]
        val p = model.walkingProbability(row)
        for (i in t until minOf(t + stride, n)) probability[i] = p
    }
    return probability
}
