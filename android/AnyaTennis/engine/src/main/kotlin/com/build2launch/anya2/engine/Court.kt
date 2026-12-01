// Court.kt  --  port of Anya2Engine/Court.swift (pipeline/anya2/court.py + walking/court.py)
//
// Court geometry: the image -> court-metres map, and the two player gates.
//
// Court frame (metres)
//   origin           near-left SINGLES corner
//   +x               along the near baseline
//   +y               away from the camera
//   near baseline    y = 0          (a server stands at y < 0)
//   far baseline     y = COURT_L = 23.77
//   singles lines    x = 0 and x = COURT_W = 8.23
//
// The two player gates, on the box's BOTTOM-CENTRE:
//   isNear()    the box bottom is closer to the near baseline than the far one
//   inBounds()  the box x-centre is inside the doubles court plus 3 ft
// NaN always answers false: a player we cannot place is excluded, not admitted.
//
// Evidence and history: docs/anya2/NOTES.md, "court.py".
package com.build2launch.anya2.engine

import kotlin.math.abs

/** An (x, y) pair. */
data class Point2(val x: Double, val y: Double)

/** A box (x1, y1, x2, y2). */
data class Box(val x1: Double, val y1: Double, val x2: Double, val y2: Double)

object Court {
    const val COURT_W = 8.23                 // singles width, metres
    const val COURT_L = 23.77                // baseline to baseline, metres
    const val MID_Y = COURT_L / 2            // 11.885
    const val ALLEY_W = 1.37                 // doubles alley, each side
    const val FT_TO_M = 0.3048
    const val MARGIN_M = 3.0 * FT_TO_M       // the 3 ft margin
    const val X_LO = -(ALLEY_W + MARGIN_M)   // -2.2844
    const val X_HI = COURT_W + ALLEY_W + MARGIN_M  // 10.5144

    /** The frame every pose pass and the tapped corners are expressed in. */
    const val ANALYSIS_WIDTH = 960
    const val ANALYSIS_HEIGHT = 540

    /** True where the point is closer to the near baseline than the far. NaN -> false. */
    fun isNear(courtY: Double): Boolean = courtY.isFinite() && abs(courtY) < abs(courtY - COURT_L)

    /** True where x is inside the doubles court plus 3 ft. NaN -> false. */
    fun inBounds(courtX: Double): Boolean = courtX.isFinite() && courtX >= X_LO && courtX <= X_HI

    /** Court metres of a box's ground point (bottom-centre); NaN in, NaN out. */
    fun project(homography: Homography, box: Box): Point2 {
        val groundX = 0.5 * (box.x1 + box.x2)
        val groundY = box.y2
        if (!(groundX.isFinite() && groundY.isFinite())) return Point2(Double.NaN, Double.NaN)
        return homography.apply(groundX, groundY)
    }
}

/** A 3x3 projective map, row-major. */
class Homography(val m: DoubleArray) {
    init { require(m.size == 9) }

    companion object {
        val identity = Homography(doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))

        /**
         * Image (analysis px) -> court metres from the four tapped singles corners,
         * in the order near-left, near-right, far-right, far-left
         * (walking.court.load_homography, i.e. cv2.getPerspectiveTransform).
         */
        fun fromCourtCorners(corners: List<Point2>): Homography {
            // Python builds both point sets as float32 arrays, so the court it
            // maps onto is 8.22999954 x 23.77000046 m, not 8.23 x 23.77.
            val w = Court.COURT_W.toFloat()
            val l = Court.COURT_L.toFloat()
            return perspectiveTransform(
                corners.map { Pair(it.x.toFloat(), it.y.toFloat()) },
                listOf(Pair(0f, 0f), Pair(w, 0f), Pair(w, l), Pair(0f, l)))
        }

        /**
         * The homography taking 4 source points to 4 destination points, computed
         * EXACTLY as cv2.getPerspectiveTransform does: u-equations in rows 0-3 and
         * v-equations in rows 4-7, the src*dst products taken in FLOAT32, then
         * OpenCV's LU with partial pivoting. Any other correct solver differs in
         * the 7th digit -- enough to tip a walking-classifier split now and then.
         */
        fun perspectiveTransform(source: List<Pair<Float, Float>>, destination: List<Pair<Float, Float>>): Homography {
            val a = DoubleArray(64)   // 8x8, row-major
            val b = DoubleArray(8)
            for (i in 0 until 4) {
                val (x, y) = source[i]
                val (u, v) = destination[i]
                a[i * 8 + 0] = x.toDouble(); a[i * 8 + 1] = y.toDouble(); a[i * 8 + 2] = 1.0
                a[(i + 4) * 8 + 3] = x.toDouble(); a[(i + 4) * 8 + 4] = y.toDouble(); a[(i + 4) * 8 + 5] = 1.0
                a[i * 8 + 6] = (-x * u).toDouble(); a[i * 8 + 7] = (-y * u).toDouble()
                a[(i + 4) * 8 + 6] = (-x * v).toDouble(); a[(i + 4) * 8 + 7] = (-y * v).toDouble()
                b[i] = u.toDouble(); b[i + 4] = v.toDouble()
            }
            solveLikeOpenCV(a, b, 8)
            return Homography(b + doubleArrayOf(1.0))
        }

        /** OpenCV's LUImpl: Gaussian elimination with partial pivoting, then back substitution. */
        private fun solveLikeOpenCV(a: DoubleArray, b: DoubleArray, m: Int) {
            for (i in 0 until m) {
                var k = i
                for (j in (i + 1) until m) if (abs(a[j * m + i]) > abs(a[k * m + i])) k = j
                if (k != i) {
                    for (j in i until m) { val t = a[i * m + j]; a[i * m + j] = a[k * m + j]; a[k * m + j] = t }
                    val t = b[i]; b[i] = b[k]; b[k] = t
                }
                val d = -1 / a[i * m + i]
                for (j in (i + 1) until m) {
                    val alpha = a[j * m + i] * d
                    for (kk in (i + 1) until m) a[j * m + kk] += alpha * a[i * m + kk]
                    b[j] += alpha * b[i]
                }
            }
            for (i in m - 1 downTo 0) {
                var s = b[i]
                for (kk in (i + 1) until m) s -= a[i * m + kk] * b[kk]
                b[i] = s / a[i * m + i]
            }
        }

        private val FLOAT_EPSILON = Math.ulp(1.0f).toDouble()
    }

    /** `cv2.perspectiveTransform` of one point. */
    fun apply(x: Double, y: Double): Point2 {
        val w = m[6] * x + m[7] * y + m[8]
        val scale = if (abs(w) > FLOAT_EPSILON) 1 / w else 0.0
        return Point2((m[0] * x + m[1] * y + m[2]) * scale, (m[3] * x + m[4] * y + m[5]) * scale)
    }

    operator fun times(rhs: Homography): Homography {
        val out = DoubleArray(9)
        for (row in 0 until 3) for (col in 0 until 3) {
            var total = 0.0
            for (k in 0 until 3) total += m[row * 3 + k] * rhs.m[k * 3 + col]
            out[row * 3 + col] = total
        }
        return Homography(out)
    }

    val inverse: Homography
        get() {
            val a = m
            val c00 = a[4] * a[8] - a[5] * a[7]
            val c01 = -(a[3] * a[8] - a[5] * a[6])
            val c02 = a[3] * a[7] - a[4] * a[6]
            val det = a[0] * c00 + a[1] * c01 + a[2] * c02
            val adjugate = doubleArrayOf(
                c00, -(a[1] * a[8] - a[2] * a[7]), a[1] * a[5] - a[2] * a[4],
                c01, a[0] * a[8] - a[2] * a[6], -(a[0] * a[5] - a[2] * a[3]),
                c02, -(a[0] * a[7] - a[1] * a[6]), a[0] * a[4] - a[1] * a[3])
            return Homography(DoubleArray(9) { adjugate[it] / det })
        }
}

/**
 * Image -> court metres AT A GIVEN SOURCE FRAME:  H_at(frame) = H_ref * W[frame].
 * With no camera movement the warp is the identity, so this is exactly the
 * fixed homography -- through the same code path.
 * Frame numbers are SOURCE frames: the one clock every decimated pass shares.
 */
class Geometry(val referenceHomography: Homography, cameraTrack: CameraTrack = CameraTrack.identity()) {
    var cameraTrack: CameraTrack = cameraTrack
        private set
    private val homographyBySample = HashMap<Int, Homography>()
    private val inverseBySample = HashMap<Int, Homography>()

    /** While recording, the camera track grows as its samples become final. */
    fun replaceCameraTrack(track: CameraTrack) {
        cameraTrack = track
        homographyBySample.clear()
        inverseBySample.clear()
    }

    /** Append final samples to the track in place. Earlier warps never change. */
    fun extendCameraTrack(frames: List<Int>, warps: List<Homography>) {
        require(frames.size == warps.size && (cameraTrack.frames.lastOrNull() ?: -1) < (frames.firstOrNull() ?: Int.MAX_VALUE))
        cameraTrack.frames.addAll(frames)
        cameraTrack.warps.addAll(warps)
    }

    fun homography(atSourceFrame: Int): Homography {
        val sample = cameraTrack.sampleIndex(atSourceFrame)
        homographyBySample[sample]?.let { return it }
        val h = referenceHomography * cameraTrack.warps[sample]
        homographyBySample[sample] = h
        return h
    }

    fun inverseHomography(atSourceFrame: Int): Homography {
        val sample = cameraTrack.sampleIndex(atSourceFrame)
        inverseBySample[sample]?.let { return it }
        val h = homography(atSourceFrame).inverse
        inverseBySample[sample] = h
        return h
    }
}

/** Sampled image -> calibration-image warps, indexed by SOURCE frame (camera.CameraTrack's data half). */
class CameraTrack(frames: List<Int>, warps: List<Homography>) {
    val frames: MutableList<Int> = ArrayList(frames)
    val warps: MutableList<Homography> = ArrayList(warps)

    init { require(frames.size == warps.size && frames.isNotEmpty()) }

    companion object {
        /** The no-op track: a camera that never moved. */
        fun identity() = CameraTrack(listOf(0), listOf(Homography.identity))
    }

    /** Index of the sample NEAREST `frame` (not the previous one). */
    fun sampleIndex(frame: Int): Int {
        // np.searchsorted (left): first index with frames[i] >= frame.
        var low = 0
        var high = frames.size
        while (low < high) {
            val mid = (low + high) / 2
            if (frames[mid] < frame) low = mid + 1 else high = mid
        }
        if (low <= 0) return 0
        if (low >= frames.size) return frames.size - 1
        return if ((frames[low] - frame) < (frame - frames[low - 1])) low else low - 1
    }
}
