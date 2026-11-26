// FarBand.kt  --  port of Anya2Engine/FarBand.swift (perceive.far_band)
//
// The far player is small, so the far pose pass runs on a native-resolution
// crop around the far baseline instead of the 960x540 frame.
//
// CAUSAL, unlike main: main grows the band to cover where the baseline lands
// under EVERY camera-track warp of the whole match (`_band_union`), which a
// live recording cannot know at the start. Here the band comes from the
// calibration frame alone -- exactly as the iOS app does.
package com.build2launch.anya2.engine

import kotlin.math.ceil
import kotlin.math.floor

object FarBandRules {
    const val FAR_BAND_UP_M = 2.8     // how high above the ground: a raised racket at the trophy
    const val FAR_BAND_PAD_M = 4.0    // along the court, each side of the far baseline
    const val FAR_BAND_EDGE_PX = 2.0  // a box this close to the crop's bottom edge is cut off
}

/** The crop, in SOURCE pixels, and how source pixels relate to analysis pixels. */
data class FarBand(
    val x1: Int, val y1: Int, val x2: Int, val y2: Int,
    val scaleX: Double, val scaleY: Double,   // source px per analysis px
) {
    val width: Int get() = x2 - x1
    val height: Int get() = y2 - y1
    /** The crop actually encoded: rounded DOWN to even sizes for 4:2:0 video. The bottom-edge rule still uses `height`. */
    val encodedWidth: Int get() = width and 1.inv()
    val encodedHeight: Int get() = height and 1.inv()

    /** Far-crop pixels -> analysis pixels (perceive._to_analysis_frame). */
    fun toAnalysis(x: Double, y: Double): Point2 =
        Point2(x / scaleX + x1.toDouble() / scaleX, y / scaleY + y1.toDouble() / scaleY)

    companion object {
        /** `imageToCourt`: the clicked homography (analysis px -> court metres). */
        fun from(imageToCourt: Homography, sourceWidth: Int, sourceHeight: Int,
                 padM: Double = FarBandRules.FAR_BAND_PAD_M, upM: Double = FarBandRules.FAR_BAND_UP_M): FarBand {
            // 1. A grid along the far baseline +/- padM, projected into the image.
            val courtToImage = imageToCourt.inverse
            val points = ArrayList<Point2>()
            for (y in listOf(Court.COURT_L - padM, Court.COURT_L + padM)) {
                for (i in 0 until 9) {
                    val x = Court.X_LO + (Court.X_HI - Court.X_LO) * i.toDouble() / 8   // np.linspace(X_LO, X_HI, 9)
                    points.add(courtToImage.apply(x, y))
                }
            }
            // 2. Their bounding box in source pixels.
            val scaleX = sourceWidth.toDouble() / Court.ANALYSIS_WIDTH.toDouble()
            val scaleY = sourceHeight.toDouble() / Court.ANALYSIS_HEIGHT.toDouble()
            val xs = points.map { it.x }
            val ys = points.map { it.y }
            val x1 = maxOf(0, floor(xs.min() * scaleX).toInt())
            val x2 = minOf(sourceWidth, ceil(xs.max() * scaleX).toInt())
            val top = maxOf(0, floor(ys.min() * scaleY).toInt())
            val y2 = minOf(sourceHeight, ceil(ys.max() * scaleY).toInt())
            // 3. Room above the ground for a raised racket: upM metres at the band's own px-per-metre.
            val pxPerMetre = (xs.max() - xs.min()) * scaleX / (Court.X_HI - Court.X_LO)
            val y1 = maxOf(0, top - pythonRound(upM * pxPerMetre))
            return FarBand(x1, y1, x2, y2, scaleX, scaleY)
        }
    }
}
