// ServeCommon.kt  --  port of Anya2Engine/ServeCommon.swift (pipeline/anya2/serve_common.py)
//
// The steps the near and far serve detectors share exactly. Each detector
// keeps its own features, constants, ready/stillness/toss scoring and timing;
// only the skeleton lives here.
//
// A serve is READY -> TROPHY -> SWING. Both detectors:
//   1. compute a per-sample `trophy` score in [0, 1]
//   2. take every run where trophy >= the detector's minimum (and, if
//      required, the player is in the allowed zone) as ONE candidate, timed
//      at the run's peak                                 [trophyCandidates]
//   3. score the swing: does the RACKET wrist (the one that was lower at the
//      trophy) rise over the head shortly after it        [swing]
//   4. combine:  shape = weighted mean of trophy and ready scores
//                p     = shape * (SWING_FLOOR + (1 - SWING_FLOOR) * swing)
//   5. keep the strongest candidate per refractory window, first within each
//      player slot, then across slots (in doubles that decides WHO served)
//
// Image y grows DOWNWARD. Every elevation is written so POSITIVE = HIGHER,
// in body heights ("bh").
package com.build2launch.anya2.engine

/** Seconds -> whole pose samples, rounded as Python does. */
fun samples(seconds: Double, fps: Double): Int = pythonRound(seconds * fps)

class TrophyCandidate(
    val runStart: Int,   // first sample of the trophy run
    val peak: Int,       // sample where the trophy score peaks
    val trophy: Double,  // trophy score at the peak
)

/** One candidate per run of trophy >= trophyMin (AND `allowed`, if required). */
fun trophyCandidates(trophy: DoubleArray, allowed: BooleanArray, trophyMin: Double, requireCourt: Boolean): List<TrophyCandidate> {
    val score = DoubleArray(trophy.size) { if (trophy[it].isNaN()) 0.0 else trophy[it] }
    val isCandidate = BooleanArray(score.size) { score[it] >= trophyMin && (!requireCourt || allowed[it]) }
    return trueRuns(isCandidate).map { run ->
        var peak = run.start
        for (i in run.start until run.stop) if (score[i] > score[peak]) peak = i   // argmax: first maximum
        TrophyCandidate(run.start, peak, score[peak])
    }
}

/** What the swing detector needs from a detector's features. */
interface SwingInputs {
    /** +1 left wrist higher, -1 right, 0 unknown. */
    val higherWristSide: DoubleArray
    /** Each wrist's height above the head, body heights. */
    val leftWristAboveHead: DoubleArray
    val rightWristAboveHead: DoubleArray
}

class Swing(
    val score: Double,            // 0..1: how far the racket wrist cleared the head
    val contactSeconds: Double?,  // time of the racket wrist's highest point
    val tossIsLeft: Boolean,      // which arm was tossing (higher wrist at the trophy)
)

/**
 * Did the racket wrist rise over the head shortly after the trophy?
 * Contact is the racket wrist's highest point in [peak + swingMin, peak + swingMax]
 * -- a position, never a velocity (at 15 Hz the strike spans about two samples).
 */
fun swing(features: SwingInputs, peak: Int, fps: Double, swingMinSeconds: Double,
          swingMaxSeconds: Double, peakAboveHeadBH: Double): Swing {
    val tossIsLeft = features.higherWristSide[peak] > 0
    val racketAboveHead = if (tossIsLeft) features.rightWristAboveHead else features.leftWristAboveHead
    val n = racketAboveHead.size
    val windowStart = minOf(n, peak + maxOf(1, samples(swingMinSeconds, fps)))
    val windowStop = minOf(n, peak + samples(swingMaxSeconds, fps) + 1)
    if (windowStop > windowStart) {
        var highest = -1
        for (i in windowStart until windowStop) {
            if (!racketAboveHead[i].isFinite()) continue
            if (highest < 0 || racketAboveHead[i] > racketAboveHead[highest]) highest = i
        }
        if (highest >= 0) {
            return Swing(ramp(racketAboveHead[highest], 0.0, peakAboveHeadBH), highest.toDouble() / fps, tossIsLeft)
        }
    }
    return Swing(0.0, null, tossIsLeft)
}

/** Weighted shape score, then gated (softly) by the swing. */
fun combineServeScore(trophy: Double, ready: Double, swing: Double,
                      trophyWeight: Double, readyWeight: Double, swingFloor: Double): Double {
    val shape = (trophyWeight * trophy + readyWeight * ready) / (trophyWeight + readyWeight)
    return shape * (swingFloor + (1 - swingFloor) * swing)
}

/** A scored serve candidate, before it becomes an Event. */
data class ServeCandidate(
    val t: Double,          // point start, seconds
    val p: Double,          // rounded to 4 places, as Python stores it
    val track: Int,
    val detail: Map<String, Double>,
)
