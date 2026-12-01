// NearEnd.kt  --  port of Anya2Engine/NearEnd.swift (pipeline/near_end.py, near_signals)
//
// Four "the point is over" signals read off the near player's pose:
//   settle       the player has gone quiet (feet and limbs)
//   turn_away    the player has turned to face the camera (shoulder order)
//   stance_drop  hands dropped AND legs straightened out of the ready crouch
//   idle_hands   a hand in the pocket at the hip
// Each is in [0, 1], 0 wherever the player is untracked. They use the walking
// classifier's pose helpers on purpose: they read the same near-player track.
//
// Evidence and history: docs/anya2/NOTES.md, "near_end.py".
package com.build2launch.anya2.engine

import kotlin.math.abs

object NearEndRules {
    val SIGNAL_NAMES = listOf("settle", "turn_away", "stance_drop", "idle_hands")
    const val MAX_GAP_S = 0.5            // fill occlusions up to this long
    const val SETTLE_SPEED_MPS = 0.55    // court speed scoring 0 (a walk is 1.0-1.5 m/s)
    const val SETTLE_LIMB_BH_S = 0.75    // wrist/ankle speed relative to the hip, body heights/s
    const val SETTLE_WIN_S = 1.2
    const val TURN_MIN_SHO_BH = 0.055    // shoulders closer than this (edge-on): no read
    const val TURN_FULL_BH = 0.14        // shoulder separation for a fully confident read
    const val TURN_WIN_S = 0.8
    const val READY_WRIST_BH = 0.06      // highest wrist this far ABOVE the hip line = ready
    const val DROP_WRIST_BH = -0.06      // ...this far below = hands dropped
    const val READY_KNEE_DEG = 152.0     // mean knee angle of an athletic crouch
    const val STRAIGHT_KNEE_DEG = 172.0  // ...and of standing upright
    const val STANCE_WIN_S = 0.8
    const val POCKET_R_BH = 0.13         // wrist this close to the same-side hip, and below it
    const val IDLE_WIN_S = 0.6
}

/** The keypoints near_end reads, as image positions. */
private class NearEndJoints(keypoints: SampleTable) {
    private fun xy(k: Int) = keypointXYWalking(kp, k)
    private val kp = keypoints
    val leftShoulder = xy(Keypoint.LEFT_SHOULDER); val rightShoulder = xy(Keypoint.RIGHT_SHOULDER)
    val leftWrist = xy(Keypoint.LEFT_WRIST); val rightWrist = xy(Keypoint.RIGHT_WRIST)
    val leftHip = xy(Keypoint.LEFT_HIP); val rightHip = xy(Keypoint.RIGHT_HIP)
    val leftKnee = xy(Keypoint.LEFT_KNEE); val rightKnee = xy(Keypoint.RIGHT_KNEE)
    val leftAnkle = xy(Keypoint.LEFT_ANKLE); val rightAnkle = xy(Keypoint.RIGHT_ANKLE)
    val hip = midpointWithFallback(leftHip, rightHip)
}

private fun zipWith(a: DoubleArray, b: DoubleArray, f: (Double, Double) -> Double) =
    DoubleArray(minOf(a.size, b.size)) { f(a[it], b[it]) }

/**
 * near_end.near_signals: the four signals for one near-player pose track.
 * `speed` is the court speed (m/s) from the walking frame signals; without it,
 * `settle` uses limbs alone.
 */
fun nearEndSignals(keypointsIn: SampleTable, boxesIn: SampleTable, fps: Double, speed: DoubleArray?): Map<String, DoubleArray> {
    val R = NearEndRules
    val n = keypointsIn.rows
    val maxGap = (R.MAX_GAP_S * fps).toInt()
    val keypoints = fillGapsBetweenSeen(keypointsIn, maxGap)
    val boxes = fillGapsBetweenSeen(boxesIn, maxGap)
    val bodyHeight = boxHeights(boxes).let { h -> DoubleArray(h.size) { if (h[it] > 1) h[it] else Double.NaN } }
    val valid = BooleanArray(n) { bodyHeight[it].isFinite() }
    val j = NearEndJoints(keypoints)

    fun smooth(x: DoubleArray, windowSeconds: Double) = nanSkippingMovingMean(x, maxOf(1, pythonRound(windowSeconds * fps)))
    fun limbSpeed(point: PointTrack) = limbSpeedRelativeToHip(point, j.hip, bodyHeight, fps)

    // settle: mean of "feet quiet" and "limbs quiet".
    val fastestLimb = zipWith(zipWith(limbSpeed(j.leftWrist), limbSpeed(j.rightWrist), ::fmaxNaN),
                              zipWith(limbSpeed(j.leftAnkle), limbSpeed(j.rightAnkle), ::fmaxNaN), ::fmaxNaN)
    val limbsQuiet = ramp(fastestLimb, R.SETTLE_LIMB_BH_S, 0.0)
    val settleRaw = speed?.let { nanMeanOfTwo(ramp(it, R.SETTLE_SPEED_MPS, 0.0), limbsQuiet) } ?: limbsQuiet

    // turn_away: turned round, the shoulder order flips. Edge-on shoulders give no read.
    val turnRaw = DoubleArray(n) { i ->
        val shoulderDx = (j.rightShoulder.xs[i] - j.leftShoulder.xs[i]) / bodyHeight[i]
        val readConfidence = ramp(abs(shoulderDx), R.TURN_MIN_SHO_BH, R.TURN_FULL_BH)
        val facingCamera = ramp(-shoulderDx, 0.0, R.TURN_FULL_BH)
        clip(readConfidence * facingCamera, 0.0, 1.0)
    }

    // stance_drop: hands dropped AND legs straight.
    val handsLow = DoubleArray(n) { i ->
        val highestWristAboveHip = (j.hip.ys[i] - fminNaN(j.leftWrist.ys[i], j.rightWrist.ys[i])) / bodyHeight[i]
        ramp(highestWristAboveHip, R.READY_WRIST_BH, R.DROP_WRIST_BH)
    }
    val kneeAngle = nanMeanOfTwo(jointAngleDegrees(j.leftHip, j.leftKnee, j.leftAnkle),
                                 jointAngleDegrees(j.rightHip, j.rightKnee, j.rightAnkle))
    val legsStraight = ramp(kneeAngle, R.READY_KNEE_DEG, R.STRAIGHT_KNEE_DEG)
    val stanceRaw = zipWith(handsLow, legsStraight, ::fminNaN)

    // idle_hands: hand to pocket -- at the hip AND dropped below it.
    val leftHipDistance = distance(j.leftWrist, j.leftHip, bodyHeight)
    val rightHipDistance = distance(j.rightWrist, j.rightHip, bodyHeight)
    val pocket = DoubleArray(n) { i ->
        val leftBelowHip = (j.leftWrist.ys[i] - j.leftHip.ys[i]) / bodyHeight[i]
        val rightBelowHip = (j.rightWrist.ys[i] - j.rightHip.ys[i]) / bodyHeight[i]
        fmaxNaN(ramp(leftHipDistance[i], R.POCKET_R_BH, 0.0) * ramp(leftBelowHip, 0.0, 0.05),
                ramp(rightHipDistance[i], R.POCKET_R_BH, 0.0) * ramp(rightBelowHip, 0.0, 0.05))
    }

    val raw = linkedMapOf(
        "settle" to smooth(settleRaw, R.SETTLE_WIN_S),
        "turn_away" to smooth(turnRaw, R.TURN_WIN_S),
        "stance_drop" to smooth(stanceRaw, R.STANCE_WIN_S),
        "idle_hands" to smooth(pocket, R.IDLE_WIN_S))
    // Missing evidence is 0, and nothing is claimed where there is no player.
    return raw.mapValues { (_, values) ->
        DoubleArray(n) { i -> if (valid[i] && values[i].isFinite()) clip(values[i], 0.0, 1.0) else 0.0 }
    }
}
