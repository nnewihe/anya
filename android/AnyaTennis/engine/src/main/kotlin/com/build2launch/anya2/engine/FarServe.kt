// FarServe.kt  --  port of Anya2Engine/FarServe.swift (pipeline/anya2/far_serve.py)
//
// A far-side serve: the same READY -> TROPHY -> SWING idea as the near serve
// (shared skeleton in ServeCommon.kt), adapted to a player 20-40 px tall:
//   - the trophy is ELEVATION ONLY (higher wrist over the head, lower wrist
//     near the shoulders); at this scale the hand split reads backwards
//   - a stillness multiplier: a server stands still before tossing, a player
//     running for a smash does not
//   - a separate toss score, reported with each serve and used by the
//     orchestrator's toss rule, never folded into p
// anya2's own pose helpers, with a 0.20 keypoint confidence floor.
//
// Evidence and history: docs/anya2/NOTES.md, "far_serve.py".
package com.build2launch.anya2.engine

import kotlin.math.abs

object FarServeRules {
    const val MAX_GAP_S = 0.5            // fill pose occlusions up to this long
    const val KP_CONF = 0.20             // keypoints at or below this confidence are ignored
    // box sanity (refuse to normalise by a bad box)
    const val BOX_H_MIN_PX = 12.0
    const val BOX_H_MAX_PX = 120.0
    const val BOX_ASPECT_MAX = 1.6       // wider than this (w/h) is a merged pair or a fragment
    const val HEAD_ABOVE_SHO_BH = 0.14   // head height above the shoulders when the head is unseen
    // ready
    const val READY_HI_MAX_BH = 0.02     // both wrists at or below the shoulder line
    const val READY_STILL_BH_S = 1.2     // limb speed (relative to hip) counted as quiet
    const val READY_WIN_S = 0.7          // smoothing window for the ready score
    const val READY_MEAN_FROM_S = 2.0    // ready = mean over [trophy - 2.0 s, trophy - 0.3 s)
    const val READY_MEAN_TO_S = 0.3
    // pre-serve stillness (the feet; ready is the arms)
    const val STILL_FROM_S = 5.0
    const val STILL_TO_S = 1.0           // window before the trophy
    const val STILL_FULL_BH_S = 0.20     // median travel at or below this = stationary
    const val STILL_NONE_BH_S = 0.55     // ...at or above this = travelling
    const val W_STILL = 0.30             // weight of the stillness multiplier
    const val STILL_UNKNOWN = 0.5        // score when the player was untracked in the window
    // trophy (elevation only), each term dilated by TROPHY_DILATE_S
    const val TROPHY_HEAD_MIN_BH = -0.02
    const val TROPHY_HEAD_FULL_BH = 0.06
    const val TROPHY_LO_MIN_BH = -0.18
    const val TROPHY_LO_FULL_BH = -0.02
    const val TROPHY_DILATE_S = 0.20
    const val TROPHY_MIN = 0.30
    // swing
    const val SWING_MIN_S = 0.06
    const val SWING_MAX_S = 0.90
    const val PEAK_ABOVE_HEAD_BH = 0.04
    // toss score: mean of four ramped parts, read from the tossing arm
    const val TOSS_PRE_FROM_S = -1.3
    const val TOSS_PRE_TO_S = -0.2       // window (rel. trophy) for "started low"
    const val TOSS_TOP_FROM_S = -0.3
    const val TOSS_TOP_TO_S = 0.6        // window for the top of the toss
    const val TOSS_LOW_NONE_BH = -0.22
    const val TOSS_LOW_FULL_BH = -0.42   // lowest wrist vs shoulders
    const val TOSS_LAT_MIN_BH = 0.07
    const val TOSS_LAT_FULL_BH = 0.17    // wrist sideways from its shoulder
    const val TOSS_HOLD_MIN_S = 0.13
    const val TOSS_HOLD_FULL_S = 0.42    // time spent above the head
    const val TOSS_PEAK_MIN_BH = 0.08
    const val TOSS_PEAK_FULL_BH = 0.17   // highest point above the head
    // combination
    const val W_TROPHY = 0.45
    const val W_READY = 0.20
    const val SWING_FLOOR = 0.45
    const val THRESHOLD = 0.75
    const val REFRACT_S = 3.0
    const val SERVE_LEAD_S = 0.90        // subtracted from the trophy-RUN START
}

/** Per pose sample, for one far player. Elevations in body heights, + = higher. */
class FarServeFeatures(
    val fps: Double,
    val valid: BooleanArray,
    val ready: DoubleArray,
    val trophy: DoubleArray,
    val leftWristAboveShoulders: DoubleArray,
    val rightWristAboveShoulders: DoubleArray,
    override val leftWristAboveHead: DoubleArray,
    override val rightWristAboveHead: DoubleArray,
    val higherWristAboveShoulders: DoubleArray,
    val lowerWristAboveShoulders: DoubleArray,
    val higherWristAboveHead: DoubleArray,
    override val higherWristSide: DoubleArray,
    val leftWristSideways: DoubleArray,
    val rightWristSideways: DoubleArray,
    val still: DoubleArray,
    val boxTravel: DoubleArray,          // box travel, body heights/s (self_move)
    val eligible: BooleanArray,
) : SwingInputs

/** Box height in px, NaN where the box is too small, too big or too wide. */
private fun saneBoxHeight(boxes: SampleTable): DoubleArray = DoubleArray(boxes.rows) { i ->
    val height = boxes[i, 3] - boxes[i, 1]
    val width = boxes[i, 2] - boxes[i, 0]
    val ok = height > FarServeRules.BOX_H_MIN_PX && height < FarServeRules.BOX_H_MAX_PX &&
        width / smax(height, 1e-6) < FarServeRules.BOX_ASPECT_MAX
    if (ok) height else Double.NaN
}

/** far_serve.serve_features for one far slot. */
fun farServeFeatures(keypointsIn: SampleTable, boxesIn: SampleTable, fps: Double, eligible: BooleanArray?): FarServeFeatures {
    val R = FarServeRules
    val n = keypointsIn.rows
    val maxGap = (R.MAX_GAP_S * fps).toInt()
    val keypoints = fillInteriorGaps(keypointsIn, maxGap)
    val boxes = fillInteriorGaps(boxesIn, maxGap)
    val bodyHeight = saneBoxHeight(boxes)

    fun xy(k: Int) = keypointXY(keypoints, k, R.KP_CONF)
    val leftShoulder = xy(Keypoint.LEFT_SHOULDER)
    val rightShoulder = xy(Keypoint.RIGHT_SHOULDER)
    val leftWrist = xy(Keypoint.LEFT_WRIST)
    val rightWrist = xy(Keypoint.RIGHT_WRIST)
    val shoulders = midpointBothRequired(leftShoulder, rightShoulder)
    val hips = midpointBothRequired(xy(Keypoint.LEFT_HIP), xy(Keypoint.RIGHT_HIP))
    val head = midpointBothRequired(midpointBothRequired(xy(Keypoint.LEFT_EAR), xy(Keypoint.RIGHT_EAR)), xy(Keypoint.NOSE))

    val leftAboveShoulders = DoubleArray(n)
    val rightAboveShoulders = DoubleArray(n)
    val leftAboveHead = DoubleArray(n)
    val rightAboveHead = DoubleArray(n)
    val higherAboveShoulders = DoubleArray(n) { Double.NaN }
    val lowerAboveShoulders = DoubleArray(n) { Double.NaN }
    val higherAboveHead = DoubleArray(n) { Double.NaN }
    val higherSide = DoubleArray(n)
    val leftSideways = DoubleArray(n) { abs(leftWrist.xs[it] - leftShoulder.xs[it]) / bodyHeight[it] }
    val rightSideways = DoubleArray(n) { abs(rightWrist.xs[it] - rightShoulder.xs[it]) / bodyHeight[it] }
    val boxTravel = boxTravelSpeed(boxes, bodyHeight, fps)
    val bothWrists = BooleanArray(n)
    for (i in 0 until n) {
        val headY = if (head.ys[i].isFinite()) head.ys[i] else shoulders.ys[i] - R.HEAD_ABOVE_SHO_BH * bodyHeight[i]
        val leftElevation = (shoulders.ys[i] - leftWrist.ys[i]) / bodyHeight[i]
        val rightElevation = (shoulders.ys[i] - rightWrist.ys[i]) / bodyHeight[i]
        leftAboveShoulders[i] = leftElevation
        rightAboveShoulders[i] = rightElevation
        leftAboveHead[i] = (headY - leftWrist.ys[i]) / bodyHeight[i]
        rightAboveHead[i] = (headY - rightWrist.ys[i]) / bodyHeight[i]
        bothWrists[i] = leftElevation.isFinite() && rightElevation.isFinite()
        if (bothWrists[i]) {
            higherAboveShoulders[i] = fmaxNaN(leftElevation, rightElevation)
            lowerAboveShoulders[i] = fminNaN(leftElevation, rightElevation)
            higherAboveHead[i] = fmaxNaN(leftAboveHead[i], rightAboveHead[i])
            higherSide[i] = if (leftElevation >= rightElevation) 1.0 else -1.0
        }
    }
    val valid = BooleanArray(n) { bodyHeight[it].isFinite() && bothWrists[it] }

    // ready: wrists carried low * limbs quiet, smoothed. Missing samples are
    // skipped, not counted as 0 (QUIRKS #9).
    val leftSpeed = limbSpeedRelativeToHip(leftWrist, hips, bodyHeight, fps)
    val rightSpeed = limbSpeedRelativeToHip(rightWrist, hips, bodyHeight, fps)
    val still = DoubleArray(n) { 1 - ramp(fmaxNaN(leftSpeed[it], rightSpeed[it]), R.READY_STILL_BH_S * 0.5, R.READY_STILL_BH_S * 1.6) }
    val carriedLow = DoubleArray(n) { 1 - ramp(higherAboveShoulders[it], R.READY_HI_MAX_BH, R.READY_HI_MAX_BH + 0.14) }
    val ready = nanSkippingMovingMean(DoubleArray(n) { carriedLow[it] * still[it] }, maxOf(1, samples(R.READY_WIN_S, fps)))

    // trophy: (higher wrist over head) * (lower wrist near shoulders)
    val dilate = maxOf(1, samples(R.TROPHY_DILATE_S, fps) * 2 + 1)
    val overHead = runningMax(ramp(higherAboveHead, R.TROPHY_HEAD_MIN_BH, R.TROPHY_HEAD_FULL_BH), dilate)
    val otherNearShoulders = runningMax(ramp(lowerAboveShoulders, R.TROPHY_LO_MIN_BH, R.TROPHY_LO_FULL_BH), dilate)
    val trophy = DoubleArray(n) { overHead[it] * otherNearShoulders[it] }
    return FarServeFeatures(fps, valid, ready, trophy, leftAboveShoulders, rightAboveShoulders,
        leftAboveHead, rightAboveHead, higherAboveShoulders, lowerAboveShoulders, higherAboveHead,
        higherSide, leftSideways, rightSideways, still, boxTravel, eligible ?: BooleanArray(n) { true })
}

/** Mean ready score over [peak - READY_MEAN_FROM_S, peak - READY_MEAN_TO_S). */
private fun readyBefore(f: FarServeFeatures, peak: Int): Double {
    val start = maxOf(0, peak - samples(FarServeRules.READY_MEAN_FROM_S, f.fps))
    val stop = maxOf(1, peak - samples(FarServeRules.READY_MEAN_TO_S, f.fps))
    val window = if (start < stop) finiteValues(f.ready.copyOfRange(start, stop)) else DoubleArray(0)
    return if (window.isEmpty()) 0.0 else mean(window)
}

/** 1 = stood still before the trophy, 0 = was travelling; STILL_UNKNOWN if untracked. */
private fun stillBefore(f: FarServeFeatures, peak: Int): Double {
    val start = maxOf(0, peak - samples(FarServeRules.STILL_FROM_S, f.fps))
    val stop = maxOf(1, peak - samples(FarServeRules.STILL_TO_S, f.fps))
    val travel = if (start < stop) finiteValues(f.boxTravel.copyOfRange(start, stop)) else DoubleArray(0)
    if (travel.isEmpty()) return FarServeRules.STILL_UNKNOWN
    return 1 - ramp(median(travel), FarServeRules.STILL_FULL_BH_S, FarServeRules.STILL_NONE_BH_S)
}

class TossScore(val toss: Double, val parts: Map<String, Double>)

/**
 * Did the tossing arm do what a toss does? Separate from p. Mean of four
 * 0..1 parts (low, lat, hold, peak) relative to the trophy peak.
 * null when the arm was not tracked -- which must not be read as a bad toss.
 */
fun farServeTossScore(f: FarServeFeatures, peak: Int, tossIsLeft: Boolean): TossScore? {
    val R = FarServeRules
    val elevation = if (tossIsLeft) f.leftWristAboveShoulders else f.rightWristAboveShoulders
    val aboveHead = if (tossIsLeft) f.leftWristAboveHead else f.rightWristAboveHead
    val sideways = if (tossIsLeft) f.leftWristSideways else f.rightWristSideways
    fun window(x: DoubleArray, fromSeconds: Double, toSeconds: Double): DoubleArray {
        val start = maxOf(0, peak + pythonRound(fromSeconds * f.fps))
        val stop = minOf(x.size, peak + pythonRound(toSeconds * f.fps))
        return if (start < stop) finiteValues(x.copyOfRange(start, stop)) else DoubleArray(0)
    }
    val beforeRise = window(elevation, R.TOSS_PRE_FROM_S, R.TOSS_PRE_TO_S)
    val topSideways = window(sideways, R.TOSS_TOP_FROM_S, R.TOSS_TOP_TO_S)
    val topAboveHead = window(aboveHead, R.TOSS_TOP_FROM_S, R.TOSS_TOP_TO_S)
    if (beforeRise.isEmpty() || topSideways.isEmpty() || topAboveHead.isEmpty()) return null
    val low = 1 - ramp(beforeRise.min(), R.TOSS_LOW_FULL_BH, R.TOSS_LOW_NONE_BH)
    val lat = ramp(median(topSideways), R.TOSS_LAT_MIN_BH, R.TOSS_LAT_FULL_BH)
    val hold = ramp(topAboveHead.count { it > 0 }.toDouble() / f.fps, R.TOSS_HOLD_MIN_S, R.TOSS_HOLD_FULL_S)
    val peakHeight = ramp(topAboveHead.max(), R.TOSS_PEAK_MIN_BH, R.TOSS_PEAK_FULL_BH)
    val parts = linkedMapOf("low" to low, "lat" to lat, "hold" to hold, "peak" to peakHeight)
    return TossScore(pythonRound(mean(doubleArrayOf(low, lat, hold, peakHeight)), 4),
        parts.mapValues { pythonRound(it.value, 3) })
}

/** far_serve.detect_serves: score every trophy candidate; keep p >= threshold. */
fun detectFarServes(f: FarServeFeatures, threshold: Double = FarServeRules.THRESHOLD,
                    requireCourt: Boolean = true, track: Int, leadSeconds: Double? = null,
                    refractSeconds: Double? = null, stillWeight: Double? = null): List<ServeCandidate> {
    val R = FarServeRules
    val fps = f.fps
    val wStill = stillWeight ?: R.W_STILL
    val serves = ArrayList<ServeCandidate>()
    for (candidate in trophyCandidates(f.trophy, f.eligible, R.TROPHY_MIN, requireCourt)) {
        val ready = readyBefore(f, candidate.peak)
        val still = stillBefore(f, candidate.peak)
        val swingResult = swing(f, candidate.peak, fps, R.SWING_MIN_S, R.SWING_MAX_S, R.PEAK_ABOVE_HEAD_BH)
        var p = combineServeScore(candidate.trophy, ready, swingResult.score, R.W_TROPHY, R.W_READY, R.SWING_FLOOR)
        p *= (1 - wStill) + wStill * still
        if (!(p >= threshold)) continue
        val detail = linkedMapOf(
            "trophy" to pythonRound(candidate.trophy, 4), "swing" to pythonRound(swingResult.score, 4),
            "ready" to pythonRound(ready, 4), "still" to pythonRound(still, 4),
            "t_trophy" to pythonRound(candidate.peak.toDouble() / fps, 3))
        swingResult.contactSeconds?.let { detail["t_contact"] = pythonRound(it, 3) }
        farServeTossScore(f, candidate.peak, swingResult.tossIsLeft)?.let { toss ->
            detail["toss"] = toss.toss
            for ((name, value) in toss.parts) detail["toss_$name"] = value
        }
        serves.add(ServeCandidate(candidate.runStart.toDouble() / fps - (leadSeconds ?: R.SERVE_LEAD_S),
            pythonRound(p, 4), track, detail))
    }
    return keepOnePerWindow(serves, refractSeconds ?: R.REFRACT_S, time = { it.t }, score = { it.p })
}

/** far_serve.detect_video: each far slot on its own, then one serve per refractory window across both slots. */
fun detectFarServes(tracks: PlayerTracks, threshold: Double = FarServeRules.THRESHOLD,
                    requireCourt: Boolean = true, leadSeconds: Double? = null,
                    refractSeconds: Double? = null, stillWeight: Double? = null): List<Event> {
    val candidates = ArrayList<ServeCandidate>()
    for (slot in Slots.far) {
        if (!tracks.wasTracked(slot)) continue
        val features = farServeFeatures(tracks.keypoints(slot), tracks.boxes(slot), tracks.fps, tracks.eligible(slot))
        candidates += detectFarServes(features, threshold, requireCourt, slot, leadSeconds, refractSeconds, stillWeight)
    }
    val kept = keepOnePerWindow(candidates, refractSeconds ?: FarServeRules.REFRACT_S, time = { it.t }, score = { it.p })
    return kept.map { Event(it.t, it.p, EventKind.FAR_SERVE, it.track, it.detail) }
}
