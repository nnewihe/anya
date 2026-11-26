// LiveAnalysis.kt  --  port of Anya2Engine/Live/LiveAnalysis.swift
//
// anya2 stages 5-8 while the match is still being recorded.
//
// Pose samples arrive in chunks. Each per-sample signal only looks a bounded
// distance into the future, so a sample's value is FINAL once enough later
// samples exist; from then on it is identical to what the batch run computes
// on the whole clip. Live analysis therefore:
//
//   - builds the player tracks sample by sample (they only look back);
//   - recomputes each per-sample signal over a window padded by its
//     dependency radius, and COMMITS only the samples that are now final;
//   - leaves to Stop only what genuinely needs the whole clip: which near slot
//     leads the end signals, the live score's normalisation, turning
//     per-sample features into events, and the orchestrator.
//
// `finish()` returns exactly what `runBatch` returns on the same detections;
// LiveAnalysisTest checks that on every corpus clip, with random chunking.
package com.build2launch.anya2.engine.live

import com.build2launch.anya2.engine.*

/** How far into the future each signal looks, in pose samples at 15 Hz. */
object LiveLookahead {
    /** Every per-sample feature: the walking classifier's +/-60-sample window plus ~12 samples of gap filling etc. */
    const val FEATURES = 80
    /** The live score's 4 s smoothing reads 29 samples ahead of the features. */
    const val LIVE_SMOOTHING = 30

    /** Seconds between a pose sample arriving and its live score being final. */
    fun lagSeconds(fps: Double): Double = (FEATURES + LIVE_SMOOTHING).toDouble() / fps
}

class LiveAnalysis(
    val fps: Double,
    val stride: Int,
    private val geometry: Geometry,
    private val walkingModel: WalkingModel,
    private val reelConfig: ReelConfig = ReelConfig(),
) {
    private val trackBuilder = TrackBuilder(fps, stride, geometry)

    // Committed per-sample signals. Index = pose sample.
    private var featuresCommitted = 0
    private val nearServe = Slots.near.associateWith { NearServeColumns(fps) }
    private val farServe = Slots.far.associateWith { FarServeColumns(fps) }
    private val activity = List(Slots.COUNT) { GrowableDoubles() }
    // The end signals depend on which near slot leads, known only at Stop,
    // so both variants are kept. Index = lead slot (0 or 1).
    private val walkingProbability = List(2) { GrowableDoubles() }
    private val nearEnd = List(2) { NearEndRules.SIGNAL_NAMES.associateWith { GrowableDoubles() } }
    private var liveCommitted = 0
    private val smoothedLive = List(2) { GrowableDoubles() }

    /** Pose samples received so far. */
    val samplesReceived: Int get() = trackBuilder.tracks.samples
    /** Pose samples whose live score is final. */
    val samplesFinal: Int get() = liveCommitted
    /** The player tracks so far (for the live status screen). */
    val tracks: PlayerTracks get() = trackBuilder.tracks

    // What has been committed so far, for the tests (committed means final).
    internal fun committedWalkingProbability(lead: Int): DoubleArray = walkingProbability[lead].toArray()
    internal fun committedSmoothedLive(lead: Int): DoubleArray = smoothedLive[lead].toArray()
    internal fun committedNearTrophy(slot: Int): DoubleArray = nearServe.getValue(slot).features().trophy

    /** Add the next pose samples (the near and far passes for the same samples). */
    fun append(samples: List<PooledSample>) {
        for (sample in samples) trackBuilder.add(sample)
        advance(finished = false)
    }

    /** The match is over: commit the tail and run the whole-clip steps. */
    fun finish(): BatchResult {
        advance(finished = true)
        val tracks = trackBuilder.tracks
        val lead = leadNearSlot(tracks)
        val endSignals = EndSignals(fps, walkingProbability[lead].toArray(),
            NearEndRules.SIGNAL_NAMES.associateWith { nearEnd[lead].getValue(it).toArray() })
        val nearServes = keepOnePerWindow(
            Slots.near.filter { tracks.wasTracked(it) }.flatMap { detectNearServes(nearServe.getValue(it).features(), track = it) },
            NearServeRules.REFRACT_S, time = { it.t }, score = { it.p })
            .map { Event(it.t, it.p, EventKind.NEAR_SERVE, it.track, it.detail) }
        val farServes = keepOnePerWindow(
            Slots.far.filter { tracks.wasTracked(it) }.flatMap { detectFarServes(farServe.getValue(it).features(), track = it) },
            FarServeRules.REFRACT_S, time = { it.t }, score = { it.p })
            .map { Event(it.t, it.p, EventKind.FAR_SERVE, it.track, it.detail) }
        val live = normaliseLiveScore(smoothedLive[lead].toArray())
        val pointEnds = detectPointEnds(live, fps)
        val reel = buildReel(nearServes, farServes, pointEnds, live, fps, tracks, reelConfig)
        return BatchResult(tracks, endSignals, nearServes, farServes, pointEnds, live, reel)
    }

    // ---- Committing

    private fun advance(finished: Boolean) {
        val available = trackBuilder.tracks.samples
        commitFeatures(if (finished) available else maxOf(featuresCommitted, available - LiveLookahead.FEATURES), available)
        commitLiveScore(if (finished) featuresCommitted else maxOf(liveCommitted, featuresCommitted - LiveLookahead.LIVE_SMOOTHING))
    }

    /** Compute every per-sample feature over [commit start - FEATURES, available) and keep rows [featuresCommitted, end). */
    private fun commitFeatures(end: Int, available: Int) {
        if (end <= featuresCommitted) return
        val windowStart = maxOf(0, featuresCommitted - LiveLookahead.FEATURES)
        val window = trackBuilder.tracks.slice(windowStart, available)
        val from = featuresCommitted - windowStart
        val until = end - windowStart

        for (slot in Slots.near) {
            val features = nearServeFeatures(window.keypoints(slot), window.boxes(slot), fps,
                window.court(slot, 1), window.eligible(slot))
            nearServe.getValue(slot).appendRows(features, from, until)
        }
        for (slot in Slots.far) {
            val features = farServeFeatures(window.keypoints(slot), window.boxes(slot), fps, window.eligible(slot))
            farServe.getValue(slot).appendRows(features, from, until)
        }
        val windowActivity = playerActivity(window)
        for (slot in 0 until Slots.COUNT) activity[slot].append(windowActivity[slot], from, until)

        for (lead in 0 until 2) {
            val pose = nearPlayerPoseForEndSignals(window, lead)
            val signals = walkingFrameSignals(pose.keypoints, pose.boxes, geometry.referenceHomography, fps, pose.onCourt)
            walkingProbability[lead].append(walkingProbabilities(signals, windowStart, featuresCommitted, end))
            val signalsNearEnd = nearEndSignals(pose.keypoints, pose.boxes, fps, signals.speed)
            for (name in NearEndRules.SIGNAL_NAMES) {
                val values = signalsNearEnd.getValue(name)
                nearEnd[lead].getValue(name).append(DoubleArray(until - from) { toFloat32Precision(values[from + it]) })
            }
        }
        featuresCommitted = end
    }

    /**
     * The walking probability for global samples [committingFrom, committingTo), from frame
     * signals of the window starting at `windowStart`. Decisions are taken every
     * `decisionStride` samples counted from the start of the CLIP, and each
     * sample takes the most recent decision -- as walking.predict does.
     */
    private fun walkingProbabilities(signals: WalkingFrameSignals, windowStart: Int, committingFrom: Int, committingTo: Int): DoubleArray {
        val decisionStride = maxOf(1, pythonRound(walkingModel.post_stride.toDouble() / stride.toDouble()))
        val firstDecision = committingFrom / decisionStride * decisionStride
        val decisions = (firstDecision until committingTo step decisionStride).toList()
        val (rows, _) = walkingWindowFeatures(signals, fps, IntArray(decisions.size) { decisions[it] - windowStart })
        val probabilities = rows.map { walkingModel.walkingProbability(it) }
        return DoubleArray(committingTo - committingFrom) {
            val sample = committingFrom + it
            probabilities[(sample / decisionStride * decisionStride - firstDecision) / decisionStride]
        }
    }

    /** The smoothed live score for samples [liveCommitted, end). Normalising it waits for Stop. */
    private fun commitLiveScore(end: Int) {
        if (end <= liveCommitted) return
        val windowStart = maxOf(0, liveCommitted - LiveLookahead.LIVE_SMOOTHING)
        val windowEnd = featuresCommitted
        val windowActivity = activity.map { it.slice(windowStart, windowEnd) }
        for (lead in 0 until 2) {
            val union = nonRallyUnion(EndSignals(fps, walkingProbability[lead].slice(windowStart, windowEnd),
                NearEndRules.SIGNAL_NAMES.associateWith { nearEnd[lead].getValue(it).slice(windowStart, windowEnd) }))
            val smoothed = smoothedLiveScore(windowActivity, union, fps, reelConfig.live_smooth_s)
            smoothedLive[lead].append(smoothed, liveCommitted - windowStart, end - windowStart)
        }
        liveCommitted = end
    }
}
