// EndSignals.kt  --  port of Anya2Engine/EndSignals.swift (run._compute_end_signals, stage 6)
//
// The walking probability and near_end's four signals, both read off ONE
// near-player pose track: the near slot with more coverage leads, and
// wherever it is empty the other near slot fills in.
package com.build2launch.anya2.engine

class EndSignals(
    val fps: Double,
    val walkingProbability: DoubleArray,
    /** near_end's four signals, rounded to float32 as Python stores them. */
    val nearEnd: Map<String, DoubleArray>,
)

class NearPlayerPose(val keypoints: SampleTable, val boxes: SampleTable, val onCourt: DoubleArray)

/** The near-player track both end signals read (run._near_player_pose_for_end_signals). */
fun nearPlayerPoseForEndSignals(tracks: PlayerTracks): NearPlayerPose =
    nearPlayerPoseForEndSignals(tracks, leadNearSlot(tracks))

/** The near slot with more coverage over the WHOLE clip (ties go to slot 0). */
fun leadNearSlot(tracks: PlayerTracks): Int {
    val seen = Slots.near.map { slot -> (0 until tracks.samples).count { tracks.boxes[(it * Slots.COUNT + slot) * 4].isFinite() } }
    return if (seen[0] >= seen[1]) 0 else 1
}

/**
 * The near-player track with `lead` as the leading slot. `onCourt` is the LEAD
 * slot's eligibility even where the other slot filled in -- kept as Python has it.
 */
fun nearPlayerPoseForEndSignals(tracks: PlayerTracks, lead: Int): NearPlayerPose {
    val other = 1 - lead
    val keypoints = tracks.keypoints(lead)
    val boxes = tracks.boxes(lead)
    val otherKeypoints = tracks.keypoints(other)
    val otherBoxes = tracks.boxes(other)
    for (i in 0 until tracks.samples) {
        if (boxes[i, 0].isFinite() || !otherBoxes[i, 0].isFinite()) continue
        for (c in 0 until 51) keypoints[i, c] = otherKeypoints[i, c]
        for (c in 0 until 4) boxes[i, c] = otherBoxes[i, c]
    }
    val onCourt = tracks.eligible(lead).let { e -> DoubleArray(e.size) { if (e[it]) 1.0 else 0.0 } }
    return NearPlayerPose(keypoints, boxes, onCourt)
}

/** Stage 6. `fixedHomography` is the calibration homography alone: the walking classifier never used the camera track. */
fun computeEndSignals(tracks: PlayerTracks, fixedHomography: Homography, walkingModel: WalkingModel): EndSignals {
    val pose = nearPlayerPoseForEndSignals(tracks)
    val frameSignals = walkingFrameSignals(pose.keypoints, pose.boxes, fixedHomography, tracks.fps, pose.onCourt)
    val probability = walkingProbability(walkingModel, frameSignals, tracks.fps, tracks.stride)
    val nearEnd = nearEndSignals(pose.keypoints, pose.boxes, tracks.fps, frameSignals.speed)
    return EndSignals(tracks.fps, probability,
        nearEnd.mapValues { (_, v) -> DoubleArray(v.size) { toFloat32Precision(v[it]) } })
}
