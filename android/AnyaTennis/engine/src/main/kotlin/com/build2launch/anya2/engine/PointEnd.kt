// PointEnd.kt  --  port of Anya2Engine/PointEnd.swift (pipeline/anya2/point_end.py)
//
// A point end from POSE ALONE. The "live" score is player activity, vetoed by
// the non-rally union (walking, and near_end's four "between points" signals);
// a point end is the FALLING EDGE of a live run. Not the onset of "looks
// dead": dead time flickers, while a real end is preceded by play.
//
// Evidence and history: docs/anya2/NOTES.md, "point_end.py".
package com.build2launch.anya2.engine

object PointEndRules {
    const val MAX_GAP_S = 0.5            // fill pose occlusions up to this long
    // player activity
    const val ACTIVITY_MIN_BOX_PX = 8.0  // boxes shorter than this are not measured
    const val ACTIVITY_KP_CONF = 0.2     // keypoint confidence floor for the limb term
    // the non-rally union: max of these and the walking probability
    val UNION_NAMES = listOf("settle", "turn_away", "stance_drop", "idle_hands")
    // the live score
    const val LIVE_SMOOTH_S = 4.0        // smoothing window; longer separates better but blurs the edge
    const val LIVE_SCALE_PCT = 90.0      // normalise by this percentile of the clip's own score
    const val LIVE_HI = 0.50             // enter "live" at or above this
    const val LIVE_LO = 0.35             // ...stay live while at or above this
    const val LIVE_MIN_S = 2.0           // ignore live runs shorter than this
    // events
    const val CONFIDENCE_LOOKAHEAD_S = 4.0  // confidence = 1 - mean live score over this window
    const val REFRACT_S = 6.0               // at most one end per this many seconds
}

/** The non-rally union: per sample, the max of near_end's four signals and the walking probability. */
fun nonRallyUnion(endSignals: EndSignals): DoubleArray {
    val n = minOf(endSignals.walkingProbability.size, endSignals.nearEnd.getValue("settle").size)
    return DoubleArray(n) { i ->
        PointEndRules.UNION_NAMES.fold(endSignals.walkingProbability[i]) { best, name ->
            val value = endSignals.nearEnd.getValue(name)[i]
            smax(best, if (value.isNaN()) 0.0 else value)
        }
    }
}

/**
 * [4 slots][N] how fast each player moves, body heights/s; NaN if untracked:
 * max(box travel across the image, fastest wrist/ankle relative to the hip).
 * Deliberately not court speed: far-player court positions carry metres of error.
 */
fun playerActivity(tracks: PlayerTracks): List<DoubleArray> {
    val R = PointEndRules
    val maxGap = (R.MAX_GAP_S * tracks.fps).toInt()
    return (0 until Slots.COUNT).map { slot ->
        val keypoints = fillInteriorGaps(tracks.keypoints(slot), maxGap)
        val boxes = fillInteriorGaps(tracks.boxes(slot), maxGap)
        val bodyHeight = boxHeights(boxes).let { h -> DoubleArray(h.size) { if (h[it] > R.ACTIVITY_MIN_BOX_PX) h[it] else Double.NaN } }
        val travel = boxTravelSpeed(boxes, bodyHeight, tracks.fps)
        val hip = midpointBothRequired(keypointXY(keypoints, Keypoint.LEFT_HIP, R.ACTIVITY_KP_CONF),
                                       keypointXY(keypoints, Keypoint.RIGHT_HIP, R.ACTIVITY_KP_CONF))
        var fastestLimb = DoubleArray(tracks.samples) { Double.NaN }
        for (joint in intArrayOf(Keypoint.LEFT_WRIST, Keypoint.RIGHT_WRIST, Keypoint.LEFT_ANKLE, Keypoint.RIGHT_ANKLE)) {
            val limb = keypointXY(keypoints, joint, R.ACTIVITY_KP_CONF)
            val speed = limbSpeedRelativeToHip(limb, hip, bodyHeight, tracks.fps)
            val previous = fastestLimb
            fastestLimb = DoubleArray(previous.size) { fmaxNaN(previous[it], speed[it]) }
        }
        DoubleArray(travel.size) { fmaxNaN(travel[it], fastestLimb[it]) }
    }
}

/**
 * The live score BEFORE normalisation: the busiest player's activity, vetoed
 * by the union, smoothed. This part only looks a bounded way ahead, so it can
 * be computed while recording.
 */
fun smoothedLiveScore(activity: List<DoubleArray>, union: DoubleArray, fps: Double, smoothSeconds: Double? = null): DoubleArray {
    val n = union.size
    val raw = DoubleArray(n) { i ->
        var near = Double.NaN
        for (s in Slots.near) near = fmaxNaN(near, activity[s][i])
        var far = Double.NaN
        for (s in Slots.far) far = fmaxNaN(far, activity[s][i])
        fmaxNaN(if (near.isNaN()) 0.0 else near, if (far.isNaN()) 0.0 else far) * (1 - union[i])
    }
    val width = maxOf(1, pythonRound((smoothSeconds ?: PointEndRules.LIVE_SMOOTH_S) * fps))
    return convolveSameMean(raw, width)
}

/** [N] "a point is in play", ~0..1, where 1 = the clip's 90th percentile. Needs the WHOLE clip. */
fun normaliseLiveScore(smoothed: DoubleArray): DoubleArray {
    val scale = smax(percentile(smoothed, PointEndRules.LIVE_SCALE_PCT), 1e-6)
    return DoubleArray(smoothed.size) { smoothed[it] / scale }
}

/** point_end.detect_ends: the falling edge of each live run of at least LIVE_MIN_S. */
fun detectPointEnds(live: DoubleArray, fps: Double, enterAt: Double = PointEndRules.LIVE_HI,
                    leaveAt: Double = PointEndRules.LIVE_LO,
                    minimumLiveSeconds: Double = PointEndRules.LIVE_MIN_S): List<Event> {
    val isLive = hysteresis(live, enterAt, leaveAt)
    val minimumRun = maxOf(1, pythonRound(minimumLiveSeconds * fps))
    val lookahead = pythonRound(PointEndRules.CONFIDENCE_LOOKAHEAD_S * fps)
    val ends = ArrayList<Event>()
    for (run in trueRuns(isLive)) {
        if (run.stop - run.start < minimumRun) continue
        val after = live.copyOfRange(run.stop, minOf(live.size, run.stop + lookahead))
        val meanAfter = if (after.isEmpty()) 1.0 else mean(after)
        ends.add(Event(run.stop.toDouble() / fps, pythonRound(clip(1 - meanAfter, 0.0, 1.0), 4), EventKind.POINT_END,
            detail = mapOf("rally_s" to pythonRound((run.stop - run.start).toDouble() / fps, 2))))
    }
    return keepOnePerWindow(ends, PointEndRules.REFRACT_S, time = { it.t }, score = { it.p })
}
