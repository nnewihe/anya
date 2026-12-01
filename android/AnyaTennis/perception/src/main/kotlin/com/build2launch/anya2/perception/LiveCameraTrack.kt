// LiveCameraTrack.kt  --  port of Anya2Perception/LiveCameraTrack.swift
// (camera.estimate's loop, _fill_failed_samples, smooth)
//
// The camera track built while recording, one sample at a time, with every
// committed warp EQUAL to what the batch rules give for the whole recording:
//   fill    a failed sample takes the previous good warp; failures before
//           the first good one take the FIRST good warp -- so nothing is
//           committed until some sample has registered
//   smooth  the running median of 5 over where 8 points land (frame corners
//           + court corners), re-fitted to a warp. Sample i's window is
//           i-2...i+2, so it is final once sample i+2 exists; only the last
//           two samples (whose window clips at the end) wait for Stop.
package com.build2launch.anya2.perception

import com.build2launch.anya2.engine.CameraTrack
import com.build2launch.anya2.engine.Homography
import com.build2launch.anya2.engine.Point2
import com.build2launch.anya2.engine.median

class LiveCameraTrack(
    /** null only in replay-from-log, where registrations are not recomputed. */
    val reference: CameraReference?,
    private val courtCorners: List<Point2>,
    val sampleStep: Int,
    private val fitter: (DoubleArray, DoubleArray) -> Homography?,
) {
    private val frames = ArrayList<Int>()
    private val registered = ArrayList<Homography?>()     // per sample, null = failed
    private val filled = ArrayList<Homography>()           // after the fill rule
    private val registrar = reference?.let { SampleRegistrar(it) }
    /** The smoothed, final warps so far (a prefix of the batch track). */
    val committed = ArrayList<Homography>()

    /** Source frames that are camera samples. */
    fun isSampleFrame(sourceFrame: Int): Boolean = sourceFrame % sampleStep == 0

    /** The source frame of the latest committed sample, or null. */
    val committedThroughFrame: Int? get() = if (committed.isEmpty()) null else frames[committed.size - 1]

    /** The most recent sample's own registration (null = failed), before fill and smoothing: what the log records. */
    val lastRegisteredWarp: Homography? get() = registered.lastOrNull()

    /** Source frames of the committed samples. */
    val committedFrames: List<Int> get() = frames.subList(0, committed.size)

    /** Register one sample frame (every `sampleStep`-th source frame, in order). */
    fun add(frame: GrayImage, sourceFrame: Int) {
        val registrar = requireNotNull(registrar) { "no calibration reference to register against" }
        add(registrar.register(frame), sourceFrame)
    }

    /** The bookkeeping half of `add`, separate so replay and tests can feed warps directly. */
    fun add(warp: Homography?, sourceFrame: Int) {
        frames.add(sourceFrame)
        registered.add(warp)
        fill()
        commitSmoothed(final = false)
    }

    /** The whole track at Stop: the last samples' clipped windows, or the unsmoothed warps when there are fewer than 5 samples. */
    fun finish(): CameraTrack {
        if (filled.size < registered.size) {   // nothing ever registered
            filled.clear()
            repeat(registered.size) { filled.add(Homography.identity) }
        }
        commitSmoothed(final = true)
        return if (frames.isEmpty()) CameraTrack.identity() else CameraTrack(frames, committed)
    }

    /** Extend `filled` as far as the fill rule allows. */
    private fun fill() {
        val firstGood = registered.indexOfFirst { it != null }
        if (firstGood < 0) return
        while (filled.size < registered.size) {
            val i = filled.size
            val warp = registered[i]
            filled.add(warp ?: if (i < firstGood) registered[firstGood]!! else filled[i - 1])
        }
    }

    private fun commitSmoothed(final: Boolean) {
        val n = filled.size
        val k = CameraRules.SMOOTH_SAMPLES
        val half = k / 2
        if (final && n < k) {
            committed.clear(); committed.addAll(filled)
            return
        }
        // Without Stop, sample i is final once i + half < n (and n >= k).
        val limit = if (final) n else if (n >= k) n - half else 0
        while (committed.size < limit) {
            val i = committed.size
            val start = minOf(maxOf(i - half, 0), n - k)
            committed.add(smoothedWarp(start, start + k, i))
        }
    }

    /** camera.smooth for one sample: median positions of the 8 points over the window, least-squares re-fit. */
    private fun smoothedWarp(from: Int, until: Int, sample: Int): Homography {
        val points = analysisFrameCorners + courtCorners
        val located = (from until until).map { j ->
            val inverse = filled[j].inverse
            points.map { inverse.apply(it.x, it.y) }
        }
        val medianPoints = DoubleArray(points.size * 2)
        for (p in points.indices) {
            medianPoints[p * 2] = median(DoubleArray(located.size) { located[it][p].x })
            medianPoints[p * 2 + 1] = median(DoubleArray(located.size) { located[it][p].y })
        }
        val target = DoubleArray(points.size * 2) { if (it % 2 == 0) points[it / 2].x else points[it / 2].y }
        val warp = fitter(medianPoints, target) ?: return filled[sample]
        return if (isSane(warp)) warp else filled[sample]
    }
}

/**
 * The registration half of the camera loop (SampleRegistrar.swift's twin):
 * each sample frame against the calibration frame, falling back to the last
 * sample that registered. It needs only the previous result, not the pose
 * samples, so the court finisher runs it on its own thread, ahead of the pose pass.
 */
class SampleRegistrar(val reference: CameraReference) {
    private var lastGood: Pair<Homography, Features>? = null

    /** The next sample frame's warp, in order (null = it failed). */
    fun register(frame: GrayImage): Homography? {
        var registration = reference.register(frame)
        val good = lastGood
        if (registration.warp == null && good != null) {
            registration = reference.registerViaLastGood(registration.features, good.first, good.second)
        }
        registration.warp?.let { lastGood = Pair(it, registration.features) }
        return registration.warp
    }
}
