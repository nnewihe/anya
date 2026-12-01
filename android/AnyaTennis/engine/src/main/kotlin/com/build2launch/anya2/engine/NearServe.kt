// NearServe.kt  --  port of Anya2Engine/NearServe.swift (pipeline/anya2/near_serve.py)
//
// A near-side serve from POSE ALONE: a ready stance (hands together on the
// grip, wrists low, still), then a trophy (one wrist high over the head, the
// other near the shoulders, hands apart), then a swing (the racket wrist
// rising over the head). Shared skeleton: ServeCommon.kt.
//
// The near player is big in the frame, so this uses the walking classifier's
// pose helpers (same near-player conventions as near_end).
//
// Evidence and history: docs/anya2/NOTES.md, "near_serve.py".
package com.build2launch.anya2.engine

object NearServeRules {
    const val MAX_GAP_S = 0.5            // fill pose occlusions up to this long
    const val HEAD_ABOVE_SHO_BH = 0.14   // head height above the shoulders when the head is unseen
    // ready
    const val TOGETHER_BH = 0.10         // wrists this close = hands together on the grip
    const val SPLIT_BH = 0.26            // ...this far apart = definitely split
    const val READY_HI_MAX_BH = 0.10     // higher wrist no more than this above the shoulders
    const val READY_STILL_BH_S = 0.9     // limb speed (relative to hip) counted as quiet
    const val READY_WIN_S = 0.7          // smoothing window for the ready score
    // trophy
    const val TROPHY_ABOVE_HEAD_BH = 0.058  // higher wrist this far over the head = full credit
    const val TROPHY_HEAD_MIN_BH = -0.02    // ...at/below head height = no credit
    const val TROPHY_LO_MIN_BH = -0.13      // lower wrist this far below the shoulders = no credit
    const val TROPHY_LO_FULL_BH = -0.052    // ...near the shoulders = full credit
    const val TROPHY_SPLIT_MIN_BH = 0.149   // hands must be at least this far apart to score
    const val TROPHY_SPLIT_RANGE_BH = 0.12  // ...and get full credit this much further apart
    const val TROPHY_DILATE_S = 0.20        // +/- window each term is max-dilated over
    const val TROPHY_MIN = 0.35             // trophy score that makes a sample a candidate
    // swing
    const val SWING_MIN_S = 0.06         // contact search starts this long after the trophy
    const val SWING_MAX_S = 0.90         // ...and ends this long after
    const val PEAK_ABOVE_HEAD_BH = 0.06  // racket wrist this far over the head = full swing
    // ready look-back
    const val READY_BACK_MIN_S = 0.20
    const val READY_BACK_MAX_S = 6.00
    // the serve zone, on the server's feet
    const val SERVE_ZONE_MIN_FT = -3.5   // up to 3.5 ft behind the baseline
    const val SERVE_ZONE_MAX_FT = 1.0    // ...and up to 1 ft inside the court
    // scoring
    const val W_TROPHY = 0.45
    const val W_READY = 0.20
    const val SWING_FLOOR = 0.45         // score multiplier kept with NO swing evidence
    const val THRESHOLD = 0.70           // report serves with p >= this
    const val REFRACT_S = 3.0            // at most one serve per this many seconds
    const val SERVE_LEAD_S = 1.75        // point start = trophy peak minus this (label convention)
}

/** Per pose sample, for one near player. Elevations in body heights, + = higher. */
class NearServeFeatures(
    val fps: Double,
    val valid: BooleanArray,                 // box usable and both wrists seen
    val ready: DoubleArray,                  // 0..1 ready-stance score (smoothed)
    val trophy: DoubleArray,                 // 0..1 trophy-shape score
    val leftWristAboveShoulders: DoubleArray,
    val rightWristAboveShoulders: DoubleArray,
    override val leftWristAboveHead: DoubleArray,
    override val rightWristAboveHead: DoubleArray,
    val higherWristAboveShoulders: DoubleArray,
    val lowerWristAboveShoulders: DoubleArray,
    val higherWristAboveHead: DoubleArray,
    override val higherWristSide: DoubleArray,   // +1 left wrist higher, -1 right, 0 unknown
    val wristGap: DoubleArray,               // distance between the wrists, body heights
    val still: DoubleArray,                  // 0..1 limbs quiet
    val inServeZone: BooleanArray,           // in the serve zone AND eligible
) : SwingInputs

/** near_serve.serve_features for one near slot. `courtY` enables the serve-zone gate; `eligible` is ANDed in. */
fun nearServeFeatures(keypointsIn: SampleTable, boxesIn: SampleTable, fps: Double,
                      courtY: DoubleArray?, eligible: BooleanArray?): NearServeFeatures {
    val R = NearServeRules
    val n = keypointsIn.rows
    val maxGap = (R.MAX_GAP_S * fps).toInt()
    val keypoints = fillGapsBetweenSeen(keypointsIn, maxGap)
    val boxes = fillGapsBetweenSeen(boxesIn, maxGap)
    val bodyHeight = boxHeights(boxes).let { h -> DoubleArray(h.size) { if (h[it] > 1) h[it] else Double.NaN } }

    fun xy(k: Int) = keypointXYWalking(keypoints, k)
    val leftWrist = xy(Keypoint.LEFT_WRIST)
    val rightWrist = xy(Keypoint.RIGHT_WRIST)
    val shoulders = midpointWithFallback(xy(Keypoint.LEFT_SHOULDER), xy(Keypoint.RIGHT_SHOULDER))
    val hips = midpointWithFallback(xy(Keypoint.LEFT_HIP), xy(Keypoint.RIGHT_HIP))
    val head = midpointWithFallback(midpointWithFallback(xy(Keypoint.LEFT_EAR), xy(Keypoint.RIGHT_EAR)), xy(Keypoint.NOSE))

    val leftAboveShoulders = DoubleArray(n)
    val rightAboveShoulders = DoubleArray(n)
    val leftAboveHead = DoubleArray(n)
    val rightAboveHead = DoubleArray(n)
    val higherAboveShoulders = DoubleArray(n) { Double.NaN }
    val lowerAboveShoulders = DoubleArray(n) { Double.NaN }
    val higherAboveHead = DoubleArray(n) { Double.NaN }
    val higherSide = DoubleArray(n)
    val wristGap = distance(leftWrist, rightWrist, bodyHeight)
    val bothWrists = BooleanArray(n)
    for (i in 0 until n) {
        // A head we cannot see sits a fixed height above the shoulders.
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

    val leftSpeed = limbSpeedRelativeToHip(leftWrist, hips, bodyHeight, fps)
    val rightSpeed = limbSpeedRelativeToHip(rightWrist, hips, bodyHeight, fps)
    val still = DoubleArray(n) { 1 - ramp(fmaxNaN(leftSpeed[it], rightSpeed[it]), R.READY_STILL_BH_S * 0.5, R.READY_STILL_BH_S * 1.6) }
    val together = DoubleArray(n) { 1 - ramp(wristGap[it], R.TOGETHER_BH, R.SPLIT_BH) }
    val carriedLow = DoubleArray(n) { 1 - ramp(higherAboveShoulders[it], R.READY_HI_MAX_BH, R.READY_HI_MAX_BH + 0.14) }
    val readyRaw = DoubleArray(n) { together[it] * carriedLow[it] * still[it] }
    val ready = nanSkippingMovingMean(readyRaw, maxOf(1, samples(R.READY_WIN_S, fps)))

    val dilate = maxOf(1, samples(R.TROPHY_DILATE_S, fps) * 2 + 1)
    val overHead = runningMax(ramp(higherAboveHead, R.TROPHY_HEAD_MIN_BH, R.TROPHY_ABOVE_HEAD_BH), dilate)
    val otherNearShoulders = runningMax(ramp(lowerAboveShoulders, R.TROPHY_LO_MIN_BH, R.TROPHY_LO_FULL_BH), dilate)
    val handsApart = runningMax(ramp(wristGap, R.TROPHY_SPLIT_MIN_BH, R.TROPHY_SPLIT_MIN_BH + R.TROPHY_SPLIT_RANGE_BH), dilate)
    val trophy = DoubleArray(n) { overHead[it] * otherNearShoulders[it] * handsApart[it] }

    val inServeZone = BooleanArray(n) { i ->
        var inZone = true
        if (courtY != null) {
            // NaN feet answer false: a server we cannot place is excluded.
            inZone = courtY[i] >= R.SERVE_ZONE_MIN_FT * Court.FT_TO_M && courtY[i] <= R.SERVE_ZONE_MAX_FT * Court.FT_TO_M
        }
        inZone && (eligible?.get(i) ?: true)
    }
    return NearServeFeatures(fps, valid, ready, trophy, leftAboveShoulders, rightAboveShoulders,
        leftAboveHead, rightAboveHead, higherAboveShoulders, lowerAboveShoulders, higherAboveHead,
        higherSide, wristGap, still, inServeZone)
}

/** near_serve.detect_serves: score every trophy candidate; keep p >= threshold. */
fun detectNearServes(f: NearServeFeatures, threshold: Double = NearServeRules.THRESHOLD,
                     requireCourt: Boolean = true, track: Int,
                     leadSeconds: Double? = null, refractSeconds: Double? = null): List<ServeCandidate> {
    val R = NearServeRules
    val fps = f.fps
    val readyFrom = samples(R.READY_BACK_MAX_S, fps)
    val readyTo = samples(R.READY_BACK_MIN_S, fps)
    val serves = ArrayList<ServeCandidate>()
    for (candidate in trophyCandidates(f.trophy, f.inServeZone, R.TROPHY_MIN, requireCourt)) {
        val first = maxOf(0, candidate.peak - readyFrom)
        val last = maxOf(0, candidate.peak - readyTo)
        val lookback = if (first < last) finiteValues(f.ready.copyOfRange(first, last)) else DoubleArray(0)
        val ready = lookback.maxOrNull() ?: 0.0
        val swingResult = swing(f, candidate.peak, fps, R.SWING_MIN_S, R.SWING_MAX_S, R.PEAK_ABOVE_HEAD_BH)
        val p = combineServeScore(candidate.trophy, ready, swingResult.score, R.W_TROPHY, R.W_READY, R.SWING_FLOOR)
        if (!(p >= threshold)) continue
        // Point start: the trophy peak minus the label lead (NOTES: "Near-serve trophy anchor").
        val start = candidate.peak.toDouble() / fps - (leadSeconds ?: R.SERVE_LEAD_S)
        val detail = linkedMapOf(
            "trophy" to pythonRound(candidate.trophy, 4), "swing" to pythonRound(swingResult.score, 4),
            "ready" to pythonRound(ready, 4), "t_trophy" to pythonRound(candidate.peak.toDouble() / fps, 3),
            "toss_arm_left" to if (swingResult.tossIsLeft) 1.0 else 0.0)
        swingResult.contactSeconds?.let { detail["t_contact"] = pythonRound(it, 3) }
        serves.add(ServeCandidate(start, pythonRound(p, 4), track, detail))
    }
    return keepOnePerWindow(serves, refractSeconds ?: R.REFRACT_S, time = { it.t }, score = { it.p })
}

/**
 * near_serve.detect_video: each near slot scored on its own (never averaged),
 * then the strongest serve kept per refractory window across both slots --
 * in doubles, that decides who served.
 */
fun detectNearServes(tracks: PlayerTracks, threshold: Double = NearServeRules.THRESHOLD,
                     requireCourt: Boolean = true, leadSeconds: Double? = null,
                     refractSeconds: Double? = null): List<Event> {
    val candidates = ArrayList<ServeCandidate>()
    for (slot in Slots.near) {
        if (!tracks.wasTracked(slot)) continue
        val features = nearServeFeatures(tracks.keypoints(slot), tracks.boxes(slot), tracks.fps,
            tracks.court(slot, 1), tracks.eligible(slot))
        candidates += detectNearServes(features, threshold, requireCourt, slot, leadSeconds, refractSeconds)
    }
    val kept = keepOnePerWindow(candidates, refractSeconds ?: NearServeRules.REFRACT_S, time = { it.t }, score = { it.p })
    return kept.map { Event(it.t, it.p, EventKind.NEAR_SERVE, it.track, it.detail) }
}
