// CameraRegistration.kt  --  port of Anya2Perception/CameraRegistration.swift
// (camera.py: register, _fit, _sane, _register_via_last_good)
//
// For a frame t, the warp W_t that maps it back onto the calibration frame,
// so court projections survive the phone being bumped:
//     court metres = H_ref * W_t * (image point at frame t)
// Each sample is registered DIRECTLY against the calibration frame (never
// chained), by ORB features + ratio-tested matches + a RANSAC homography,
// refined on the court-surface matches alone when those agree. A failed
// sample tries once more through the last sample that did register.
//
// All images are greyscale at the analysis size, 960x540. The OpenCV calls
// themselves sit behind `OpenCvOps` (the Android app binds OpenCV 4.12.0,
// the version iOS vendors), so the decisions here test on the JVM.
package com.build2launch.anya2.perception

import com.build2launch.anya2.engine.Court
import com.build2launch.anya2.engine.Homography
import com.build2launch.anya2.engine.Point2
import com.build2launch.anya2.engine.pythonRound
import kotlin.math.abs
import kotlin.math.hypot

object CameraRules {
    const val SAMPLE_FPS = 5.0          // samples per second; a jostle is a step, not a signal
    const val ORB_FEATURES = 4000       // high, so the low-texture court still gets features
    const val LOWE_RATIO = 0.75         // ratio test for a good match
    const val RANSAC_PX = 3.0
    const val RANSAC_ITERATIONS = 5000
    const val RANSAC_CONFIDENCE = 0.999
    const val MIN_INLIERS = 30          // fewer than this and the fit is not evidence
    // The ground-plane re-fit replaces the global fit only with at least this
    // many inliers AND court corners within GROUND_AGREE_PX of the global fit's.
    const val MIN_GROUND_INLIERS = 60
    const val GROUND_AGREE_PX = 4.0
    const val MAX_SHIFT_PX = 240.0      // no frame corner may move more than this
    const val AREA_LO = 0.70
    const val AREA_HI = 1.45            // warped frame area / original area
    const val SMOOTH_SAMPLES = 5        // running-median width (1 s at 5 Hz)
    const val COURT_MASK_PAD_PX = 25    // the court lines sit at the quad's edge

    /** Source frames between camera samples (camera.estimate). */
    fun sampleStep(sourceFPS: Double): Int = maxOf(1, pythonRound(sourceFPS / SAMPLE_FPS))
}

/** ORB features of one frame (camera._detect): points [count, 2]; descriptors [count, 32], null when too few. */
class Features(val points: FloatArray, val descriptors: ByteArray?) {
    val count: Int get() = points.size / 2

    companion object {
        val none = Features(FloatArray(0), null)
    }
}

/** A RANSAC (or least-squares) homography and its inlier mask. */
class HomographyFit(val warp: Homography, val inliers: BooleanArray)

/** The OpenCV calls camera registration makes, exactly as camera.py makes them. */
interface OpenCvOps {
    /** ORB::create(maxFeatures).detectAndCompute; at least 8 features or `Features.none`. */
    fun orbFeatures(frame: GrayImage, maxFeatures: Int): Features
    /** knnMatch(k=2) + Lowe's ratio test: (query index, train index) pairs. FLANN-LSH(6,12,1)/Search(32), else BFMatcher(HAMMING). */
    fun ratioMatches(query: ByteArray, train: ByteArray, approximate: Boolean, ratio: Double): List<Pair<Int, Int>>
    /** findHomography(RANSAC, threshold, maxIters, confidence); null when it fails. Points flattened (x, y). */
    fun ransacHomography(source: FloatArray, destination: FloatArray, threshold: Double, maxIterations: Int, confidence: Double): HomographyFit?
    /** findHomography(method 0): plain least squares over point pairs (flattened x, y). */
    fun leastSquaresHomography(source: DoubleArray, target: DoubleArray): Homography?
    /** fillConvexPoly of the 4 corners (int32), then dilate with a (2 * pad + 1) square. width * height bytes. */
    fun courtMask(corners: IntArray, width: Int, height: Int, padPixels: Int): ByteArray
}

/** One registration's answer. */
class Registration(val warp: Homography?, val inliers: Int, val features: Features)

class BadCourtCorners : Exception("the four court corners are not usable")
class NoFeaturesInCalibrationFrame : Exception("the calibration frame has too little texture to register against")

/** The calibration frame, and everything registering against it needs. */
class CameraReference(calibrationFrame: GrayImage, val courtCorners: List<Point2>, private val cv: OpenCvOps) {
    internal val features: Features
    private val courtMask: ByteArray
    private val width = calibrationFrame.width
    private val height = calibrationFrame.height

    init {
        if (courtCorners.size != 4 || !courtCorners.all { it.x.isFinite() && it.y.isFinite() && abs(it.x) < 1e5 && abs(it.y) < 1e5 }) {
            throw BadCourtCorners()
        }
        features = cv.orbFeatures(calibrationFrame, CameraRules.ORB_FEATURES)
        if (features.descriptors == null) throw NoFeaturesInCalibrationFrame()
        // camera._court_mask: corners truncated to int32, as numpy's astype does.
        val corners = IntArray(8) { i -> (if (i % 2 == 0) courtCorners[i / 2].x else courtCorners[i / 2].y).toInt() }
        courtMask = cv.courtMask(corners, width, height, CameraRules.COURT_MASK_PAD_PX)
        if (courtMask.size != width * height) throw BadCourtCorners()
    }

    /** Which calibration-frame points fall on the (dilated) court surface. */
    internal fun isOnCourt(x: Float, y: Float): Boolean {
        val column = Math.rint(x.toDouble()).toInt().coerceIn(0, width - 1)
        val row = Math.rint(y.toDouble()).toInt().coerceIn(0, height - 1)
        return courtMask[row * width + column].toInt() != 0
    }

    /** camera.register: warp `frame` onto the calibration frame; the approximate match is retried with brute force. */
    fun register(frame: GrayImage): Registration {
        val current = cv.orbFeatures(frame, CameraRules.ORB_FEATURES)
        for (approximate in listOf(true, false)) {
            val (source, destination) = ratioMatches(current, features, approximate)
            val fit = fitWarp(source, destination, { x, y -> isOnCourt(x, y) }, courtCorners)
            if (fit.first != null) return Registration(fit.first, fit.second, current)
        }
        return Registration(null, 0, current)
    }

    /** camera._register_via_last_good: match against the last sample that registered and compose. One link only. */
    fun registerViaLastGood(current: Features, lastGoodWarp: Homography, lastGoodFeatures: Features): Registration {
        for (approximate in listOf(true, false)) {
            val (source, destination) = ratioMatches(current, lastGoodFeatures, approximate)
            val link = fitWarp(source, destination, { _, _ -> true }, null)
            val warp = link.first
            if (warp != null) {
                val composed = lastGoodWarp * warp
                return if (isSane(composed)) Registration(composed, link.second, current) else Registration(null, 0, current)
            }
        }
        return Registration(null, 0, current)
    }

    /** camera._match: ratio-tested correspondences as float32 point pairs. */
    private fun ratioMatches(current: Features, reference: Features, approximate: Boolean): Pair<FloatArray, FloatArray> {
        val query = current.descriptors
        val train = reference.descriptors
        if (query == null || train == null || current.count < 2 || reference.count < 2) return Pair(FloatArray(0), FloatArray(0))
        val pairs = cv.ratioMatches(query, train, approximate, CameraRules.LOWE_RATIO)
        val source = FloatArray(pairs.size * 2)
        val destination = FloatArray(pairs.size * 2)
        for ((i, pair) in pairs.withIndex()) {
            val (q, t) = pair
            source[i * 2] = current.points[q * 2]; source[i * 2 + 1] = current.points[q * 2 + 1]
            destination[i * 2] = reference.points[t * 2]; destination[i * 2 + 1] = reference.points[t * 2 + 1]
        }
        return Pair(source, destination)
    }

    /**
     * camera._fit: global RANSAC homography, then the ground-plane re-fit if it
     * earns it. `probe` (the court corners) is where the two fits are compared;
     * without it the global fit is returned as is.
     */
    private fun fitWarp(source: FloatArray, destination: FloatArray, onCourt: (Float, Float) -> Boolean,
                        probe: List<Point2>?): Pair<Homography?, Int> {
        fun ransac(s: FloatArray, d: FloatArray) =
            cv.ransacHomography(s, d, CameraRules.RANSAC_PX, CameraRules.RANSAC_ITERATIONS, CameraRules.RANSAC_CONFIDENCE)
        val pairs = source.size / 2
        if (pairs < CameraRules.MIN_INLIERS) return Pair(null, 0)
        val global = ransac(source, destination) ?: return Pair(null, 0)
        val globalCount = global.inliers.count { it }
        if (globalCount < CameraRules.MIN_INLIERS || !isSane(global.warp)) return Pair(null, 0)
        if (probe == null) return Pair(global.warp, globalCount)

        val groundPairs = (0 until pairs).filter { global.inliers[it] && onCourt(destination[it * 2], destination[it * 2 + 1]) }
        if (groundPairs.size < CameraRules.MIN_GROUND_INLIERS) return Pair(global.warp, globalCount)
        val gs = FloatArray(groundPairs.size * 2)
        val gd = FloatArray(groundPairs.size * 2)
        for ((i, p) in groundPairs.withIndex()) {
            gs[i * 2] = source[p * 2]; gs[i * 2 + 1] = source[p * 2 + 1]
            gd[i * 2] = destination[p * 2]; gd[i * 2 + 1] = destination[p * 2 + 1]
        }
        val ground = ransac(gs, gd)
        if (ground == null || !isSane(ground.warp)) return Pair(global.warp, globalCount)
        val groundCount = ground.inliers.count { it }
        if (groundCount < CameraRules.MIN_GROUND_INLIERS) return Pair(global.warp, globalCount)
        // Agreement gate: the re-fit may refine the global fit, not replace it.
        val disagreement = probe.maxOf { corner ->
            val a = global.warp.apply(corner.x, corner.y)
            val b = ground.warp.apply(corner.x, corner.y)
            hypot(a.x - b.x, a.y - b.y)
        }
        return if (disagreement > CameraRules.GROUND_AGREE_PX) Pair(global.warp, globalCount) else Pair(ground.warp, groundCount)
    }
}

val analysisFrameCorners: List<Point2> = listOf(
    Point2(0.0, 0.0), Point2(Court.ANALYSIS_WIDTH.toDouble(), 0.0),
    Point2(Court.ANALYSIS_WIDTH.toDouble(), Court.ANALYSIS_HEIGHT.toDouble()), Point2(0.0, Court.ANALYSIS_HEIGHT.toDouble()))

/**
 * camera._sane: reject a warp that folds, collapses or flings the frame.
 * Not a quality score -- a wrong fit is wildly wrong, and this only has to catch that.
 */
fun isSane(warp: Homography): Boolean {
    if (!warp.m.all { it.isFinite() }) return false
    val warped = analysisFrameCorners.map { warp.apply(it.x, it.y) }
    if (!warped.all { it.x.isFinite() && it.y.isFinite() }) return false
    for ((moved, corner) in warped.zip(analysisFrameCorners)) {
        if (maxOf(abs(moved.x - corner.x), abs(moved.y - corner.y)) > CameraRules.MAX_SHIFT_PX) return false
    }
    // Signed (shoelace) area: negative means the quad was folded over.
    var twiceArea = 0.0
    for (i in 0 until 4) {
        val a = warped[i]
        val b = warped[(i + 1) % 4]
        twiceArea += a.x * b.y - a.y * b.x
    }
    val ratio = 0.5 * twiceArea / (Court.ANALYSIS_WIDTH * Court.ANALYSIS_HEIGHT).toDouble()
    return ratio >= CameraRules.AREA_LO && ratio <= CameraRules.AREA_HI
}
