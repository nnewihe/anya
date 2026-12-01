// Perceive.kt  --  port of Anya2Perception/Perceive.swift
// (perceive.near / perceive.far / _people_in_result / _to_analysis_frame)
//
// One pose sample = two model calls:
//   near pass  the whole frame at 960x540 (analysis px), letterboxed to 640
//   far pass   the far band at native resolution, letterboxed to 960, then
//              mapped back to analysis px
// Each pass keeps its MAX_PERSONS most confident people; the far pass then
// drops anyone whose box bottom touches the crop's lower edge (the crop cut
// them off). The order matters and is main's: keep the top 8 FIRST, then drop.
package com.build2launch.anya2.perception

import com.build2launch.anya2.engine.Court
import com.build2launch.anya2.engine.FarBand
import com.build2launch.anya2.engine.FarBandRules
import com.build2launch.anya2.engine.PooledSample
import com.build2launch.anya2.engine.pythonRound

object PerceiveRules {
    const val N_KEYPOINTS = 17
    const val MAX_PERSONS = 8      // people kept per frame, highest confidence first
    const val POSE_FPS = 15.0      // pose samples per second, both passes
    const val FAR_IMGSZ = 960      // the far player is at the model's limit; 768 lost recall
    const val NEAR_IMGSZ = 640     // near players are large; 640 is as accurate and cheaper

    /** perceive._stride_for: (integer stride >= 1, the rate it gives). */
    fun stride(sourceFPS: Double, poseFPS: Double = POSE_FPS): Pair<Int, Double> {
        val stride = maxOf(1, pythonRound(sourceFPS / poseFPS))
        return Pair(stride, sourceFPS / stride)
    }
}

/** Far-band pixels -> analysis pixels, applied in float32 as numpy does. */
data class AnalysisMapping(val scaleX: Float, val offsetX: Float, val scaleY: Float, val offsetY: Float) {
    companion object {
        val identity = AnalysisMapping(1f, 0f, 1f, 0f)

        /** perceive.far: offset = crop / scale, scale = 1 / scale (Python floats, cast to float32). */
        fun of(band: FarBand) = AnalysisMapping((1 / band.scaleX).toFloat(), (band.x1.toDouble() / band.scaleX).toFloat(),
            (1 / band.scaleY).toFloat(), (band.y1.toDouble() / band.scaleY).toFloat())
    }
}

/** One pass's people for one sample, in the PoseDetections row layout: MAX_PERSONS rows, NaN where nobody is. */
class PassRow(
    val keypoints: FloatArray = FloatArray(PerceiveRules.MAX_PERSONS * 51) { Float.NaN },
    val boxes: FloatArray = FloatArray(PerceiveRules.MAX_PERSONS * 4) { Float.NaN },
    val confidences: FloatArray = FloatArray(PerceiveRules.MAX_PERSONS) { Float.NaN },
) {
    /** How many rows hold someone (they are packed from the top). */
    val people: Int get() = confidences.indexOfFirst { it.isNaN() }.let { if (it < 0) confidences.size else it }

    companion object {
        /**
         * `people` in the pass's own image pixels, most confident first.
         * `bottomEdge`: the far crop's height (drop boxes touching it), or null.
         */
        fun of(people: List<DetectedPerson>, bottomEdge: Double? = null, toAnalysis: AnalysisMapping = AnalysisMapping.identity): PassRow {
            val row = PassRow()
            var kept = people.take(PerceiveRules.MAX_PERSONS)
            if (bottomEdge != null) kept = kept.filter { it.box.y2.toFloat() < (bottomEdge - FarBandRules.FAR_BAND_EDGE_PX).toFloat() }
            val m = toAnalysis
            for ((r, person) in kept.withIndex()) {
                row.boxes[r * 4] = person.box.x1.toFloat() * m.scaleX + m.offsetX
                row.boxes[r * 4 + 1] = person.box.y1.toFloat() * m.scaleY + m.offsetY
                row.boxes[r * 4 + 2] = person.box.x2.toFloat() * m.scaleX + m.offsetX
                row.boxes[r * 4 + 3] = person.box.y2.toFloat() * m.scaleY + m.offsetY
                row.confidences[r] = person.confidence.toFloat()
                for (k in 0 until PerceiveRules.N_KEYPOINTS) {
                    val base = r * 51 + k * 3
                    row.keypoints[base] = person.keypoints[k * 3].toFloat() * m.scaleX + m.offsetX
                    row.keypoints[base + 1] = person.keypoints[k * 3 + 1].toFloat() * m.scaleY + m.offsetY
                    row.keypoints[base + 2] = person.keypoints[k * 3 + 2].toFloat()
                }
            }
            return row
        }
    }
}

/** Both passes for one sample. */
class PerceivedSample(val near: PassRow, val far: PassRow) {
    /** The tracker's input: near people first, then far, as tracks.build concatenates them. */
    val pooled: PooledSample
        get() = PooledSample(2 * PerceiveRules.MAX_PERSONS, near.keypoints + far.keypoints,
            near.boxes + far.boxes, near.confidences + far.confidences)
}

/**
 * Runs the pose model on one letterboxed BGR image and returns its three raw
 * maps. The Android app implements this with LiteRT; ONE RUNNER PER PASS, as
 * on iOS, because accelerators re-plan when an instance's input shape changes.
 */
interface PoseRunner {
    fun run(input: BgrImage): List<RawPoseMap>
}

/** The near pass alone: needs no court, so it runs while recording. Not for two threads at once. */
class NearPass(private val model: PoseRunner) {
    val geometry = LetterboxGeometry(Court.ANALYSIS_WIDTH, Court.ANALYSIS_HEIGHT, PerceiveRules.NEAR_IMGSZ)
    private val input = BgrImage(geometry.inputWidth, geometry.inputHeight)

    /** `frame`: the 960x540 analysis frame. */
    fun people(frame: BgrImage): PassRow = PassRow.of(decodePeople(model.run(letterbox(frame, geometry, out = input)), geometry))
}

/** The far pass alone: needs the far band, so it runs once the court is known. Not for two threads at once. */
class FarPass(private val model: PoseRunner, val band: FarBand) {
    val geometry = LetterboxGeometry(band.encodedWidth, band.encodedHeight, PerceiveRules.FAR_IMGSZ)
    private val toAnalysis = AnalysisMapping.of(band)
    private val input = BgrImage(geometry.inputWidth, geometry.inputHeight)

    /**
     * The even-aligned source crop that contains the band (a 4:2:0 frame can
     * only be cut on whole chroma samples), and where the band sits inside it.
     */
    val alignedCrop: Pair<Region, Region>
        get() {
            val x = band.x1 and 1.inv()
            val y = band.y1 and 1.inv()
            val width = (band.x1 + band.encodedWidth - x + 1) and 1.inv()
            val height = (band.y1 + band.encodedHeight - y + 1) and 1.inv()
            return Pair(Region(x, y, width, height), Region(band.x1 - x, band.y1 - y, band.encodedWidth, band.encodedHeight))
        }

    /**
     * `bandFrame`: the far band at native resolution (encoded size), or a
     * larger crop of the source with the band at `region` (see alignedCrop).
     */
    fun people(bandFrame: BgrImage, region: Region = Region(0, 0, bandFrame.width, bandFrame.height)): PassRow =
        PassRow.of(decodePeople(model.run(letterbox(bandFrame, geometry, region, out = input)), geometry),
            band.height.toDouble(), toAnalysis)
}

/** Both passes on one sample (tests, the bench, logs from older builds). */
class Perceiver(nearModel: PoseRunner, farModel: PoseRunner, val band: FarBand) {
    private val nearPass = NearPass(nearModel)
    private val farPass = FarPass(farModel, band)
    val nearGeometry get() = nearPass.geometry
    val farGeometry get() = farPass.geometry

    /** `nearFrame`: the 960x540 frame. `farBandFrame`: the far band at native resolution (encoded size). */
    fun perceive(nearFrame: BgrImage, farBandFrame: BgrImage): PerceivedSample =
        PerceivedSample(near(nearFrame), far(farBandFrame))

    /**
     * The two passes on their own. They share nothing (each has its model and
     * input buffer), so they can run on two threads at once; one pass must not
     * be run from two threads at once.
     */
    fun near(nearFrame: BgrImage): PassRow = nearPass.people(nearFrame)

    fun far(farBandFrame: BgrImage): PassRow = farPass.people(farBandFrame)
}
