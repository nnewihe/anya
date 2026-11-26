// BatchRun.kt  --  port of Anya2Engine/BatchRun.swift (stages 5-8 of pipeline/anya2/run.py)
//
//   5 tracks       <=2 near + <=2 far player slots        (Tracks.kt)
//   6 end signals  walking probability + near_end         (EndSignals.kt)
//   7 detectors    near serves, far serves, point ends    (NearServe, FarServe, PointEnd)
//   8 assemble     serves + ends -> segments              (Orchestrator.kt)
//
// This is the reference the live (incremental) pipeline must reproduce exactly.
package com.build2launch.anya2.engine

class BatchResult(
    val tracks: PlayerTracks,
    val endSignals: EndSignals,
    val nearServes: List<Event>,
    val farServes: List<Event>,
    val pointEnds: List<Event>,
    val live: DoubleArray,   // the normalised live score the orchestrator used
    val reel: Reel,
)

fun runBatch(near: PoseDetections, far: PoseDetections?, geometry: Geometry,
             walkingModel: WalkingModel, reelConfig: ReelConfig = ReelConfig()): BatchResult {
    val tracks = buildTracks(near, far, geometry)                                              // 5
    // The walking classifier reads the FIXED calibration homography, never the camera track.
    val endSignals = computeEndSignals(tracks, geometry.referenceHomography, walkingModel)    // 6
    val nearServes = detectNearServes(tracks)                                                  // 7
    val farServes = detectFarServes(tracks)
    val union = nonRallyUnion(endSignals)
    val activity = playerActivity(tracks).map { it.copyOfRange(0, minOf(it.size, union.size)) }
    val live = normaliseLiveScore(smoothedLiveScore(activity, union, tracks.fps, reelConfig.live_smooth_s))
    val pointEnds = detectPointEnds(live, tracks.fps)
    val reel = buildReel(nearServes, farServes, pointEnds, live, tracks.fps, tracks, reelConfig)  // 8
    return BatchResult(tracks, endSignals, nearServes, farServes, pointEnds, live, reel)
}
