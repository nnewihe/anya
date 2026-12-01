package com.build2launch.anya2.perception

/** A packed 8-bit BGR image (cv2's layout): `width * height * 3` bytes, no row padding. */
class BgrImage(val width: Int, val height: Int, val pixels: ByteArray = ByteArray(width * height * 3)) {
    init { require(pixels.size >= width * height * 3) }
}

/** A dense 8-bit greyscale image. */
class GrayImage(val width: Int, val height: Int, val pixels: ByteArray = ByteArray(width * height))

/**
 * cv2.cvtColor(BGR2GRAY) on 8-bit frames, bit for bit, as the OpenCV that
 * camera.py runs (4.13 in anya-build) computes it: weights 0.114, 0.587,
 * 0.299 in 15-bit fixed point (3735, 19235, 9798, summing to 2^15), rounded.
 * NOT the 14-bit weights (1868, 9617, 4899) older OpenCVs and the iOS port
 * use: those differ from cv2 4.13 on ~0.1% of pixels (BitExactFixturesTest).
 * Camera registration runs ORB on these, so they must match what camera.py feeds it.
 */
fun grayscale(frame: BgrImage): GrayImage {
    val out = GrayImage(frame.width, frame.height)
    val p = frame.pixels
    for (i in 0 until frame.width * frame.height) {
        val b = p[i * 3].toInt() and 0xFF
        val g = p[i * 3 + 1].toInt() and 0xFF
        val r = p[i * 3 + 2].toInt() and 0xFF
        out.pixels[i] = ((b * 3735 + g * 19235 + r * 9798 + (1 shl 14)) shr 15).toByte()
    }
    return out
}
