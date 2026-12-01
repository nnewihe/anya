// NativeOpenCv.kt -- OpenCvOps (camera registration's OpenCV calls) through the
// JNI library in src/main/cpp, the Android twin of Anya2OpenCV.mm. OpenCV 4.12.0,
// the release the iOS app builds (tools/build_opencv.sh).
package com.build2launch.anyatennis.analysis

import com.build2launch.anya2.engine.Homography
import com.build2launch.anya2.perception.Features
import com.build2launch.anya2.perception.GrayImage
import com.build2launch.anya2.perception.HomographyFit
import com.build2launch.anya2.perception.OpenCvOps
import java.nio.ByteBuffer
import java.nio.ByteOrder

object NativeOpenCv : OpenCvOps {
    init { System.loadLibrary("anya2opencv") }

    @JvmStatic private external fun nativeOrbFeatures(gray: ByteArray, width: Int, height: Int, maxFeatures: Int): Array<ByteArray>?
    @JvmStatic private external fun nativeRatioMatches(query: ByteArray, train: ByteArray, approximate: Boolean, ratio: Double): IntArray
    @JvmStatic private external fun nativeRansacHomography(
        source: FloatArray, destination: FloatArray, threshold: Double, maxIterations: Int, confidence: Double,
    ): Array<Any>?
    @JvmStatic private external fun nativeLeastSquaresHomography(source: DoubleArray, target: DoubleArray): DoubleArray?
    @JvmStatic private external fun nativeCourtMask(corners: IntArray, width: Int, height: Int, pad: Int): ByteArray

    override fun orbFeatures(frame: GrayImage, maxFeatures: Int): Features {
        val found = nativeOrbFeatures(frame.pixels, frame.width, frame.height, maxFeatures) ?: return Features.none
        val floats = ByteBuffer.wrap(found[0]).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val points = FloatArray(floats.remaining()).also { floats.get(it) }
        if (points.size / 2 < 8) return Features.none
        return Features(points, found[1])
    }

    override fun ratioMatches(query: ByteArray, train: ByteArray, approximate: Boolean, ratio: Double): List<Pair<Int, Int>> {
        val flat = nativeRatioMatches(query, train, approximate, ratio)
        return List(flat.size / 2) { Pair(flat[2 * it], flat[2 * it + 1]) }
    }

    override fun ransacHomography(
        source: FloatArray, destination: FloatArray, threshold: Double, maxIterations: Int, confidence: Double,
    ): HomographyFit? {
        val fit = nativeRansacHomography(source, destination, threshold, maxIterations, confidence) ?: return null
        val mask = fit[1] as ByteArray
        return HomographyFit(Homography(fit[0] as DoubleArray), BooleanArray(mask.size) { mask[it].toInt() != 0 })
    }

    override fun leastSquaresHomography(source: DoubleArray, target: DoubleArray): Homography? =
        nativeLeastSquaresHomography(source, target)?.let { Homography(it) }

    override fun courtMask(corners: IntArray, width: Int, height: Int, padPixels: Int): ByteArray =
        nativeCourtMask(corners, width, height, padPixels)
}
