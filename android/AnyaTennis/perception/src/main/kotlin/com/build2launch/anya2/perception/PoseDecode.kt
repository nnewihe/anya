// PoseDecode.kt  --  the decode half of Anya2Perception/PoseModel.swift
//
// The pose model ends at the head's three RAW maps (p8, p16, p32, each
// [116, H/s, W/s]) so that one model serves every input shape; decoding them
// here is the same arithmetic as Ultralytics':
//   box      4 sides x 16-bin distribution ("DFL"): softmax, expected bin,
//            then (cell centre -+ distance) x stride
//   score    sigmoid of the person logit
//   keypoint (offset x 2 + cell centre - 0.5) x stride; visibility = sigmoid
// then NMS exactly as Ultralytics: score strictly above POSE_CONF, greedy,
// suppress IoU above POSE_IOU, at most 300 people.
//
// The model runtime (LiteRT on Android) only has to hand over the raw maps
// through `RawPoseMap`, in whatever memory layout it produced them.
package com.build2launch.anya2.perception

import com.build2launch.anya2.engine.Box
import com.build2launch.anya2.engine.stableSorted
import java.lang.StrictMath

object PoseModelRules {
    const val POSE_CONF = 0.20     // perceive.py POSE_CONF
    const val POSE_IOU = 0.70      // Ultralytics' default NMS IoU (perceive.py never overrides it)
    const val MAX_DETECTIONS = 300 // Ultralytics' max_det
    val STRIDES = intArrayOf(8, 16, 32)
    const val DFL_BINS = 16
    const val CHANNELS = 4 * 16 + 1 + 17 * 3   // 116
}

/** One person the model found, in the coordinates of the image it was given. */
class DetectedPerson(var box: Box, val confidence: Double, val keypoints: DoubleArray /* 17 x (x, y, visibility) */)

/** One raw head map for one stride: `value(channel, row, column)`, 116 channels. */
interface RawPoseMap {
    val stride: Int
    val height: Int
    val width: Int
    fun value(channel: Int, row: Int, column: Int): Double
}

/** People in the three raw maps of one letterboxed image, mapped back to the SOURCE frame's pixels. */
fun decodePeople(maps: List<RawPoseMap>, geometry: LetterboxGeometry): List<DetectedPerson> {
    val candidates = ArrayList<DetectedPerson>()
    for (map in maps) decode(map, candidates)
    return nonMaximumSuppression(candidates).map { person ->
        val topLeft = geometry.toSource(person.box.x1, person.box.y1)
        val bottomRight = geometry.toSource(person.box.x2, person.box.y2)
        val keypoints = person.keypoints.copyOf()
        for (k in 0 until 17) {
            val p = geometry.toSource(keypoints[k * 3], keypoints[k * 3 + 1])
            keypoints[k * 3] = p.x; keypoints[k * 3 + 1] = p.y
        }
        DetectedPerson(Box(topLeft.x, topLeft.y, bottomRight.x, bottomRight.y), person.confidence, keypoints)
    }
}

private fun sigmoid(x: Double): Double = 1 / (1 + StrictMath.exp(-x))

/** One raw map -> people with score > POSE_CONF. */
private fun decode(map: RawPoseMap, people: MutableList<DetectedPerson>) {
    val s = map.stride.toDouble()
    val bins = DoubleArray(PoseModelRules.DFL_BINS)
    for (row in 0 until map.height) for (column in 0 until map.width) {
        val score = sigmoid(map.value(64, row, column))
        if (!(score > PoseModelRules.POSE_CONF)) continue
        val cx = column + 0.5
        val cy = row + 0.5
        val sides = DoubleArray(4)   // left, top, right, bottom
        for (side in 0 until 4) {
            var peak = Double.NEGATIVE_INFINITY
            for (b in 0 until PoseModelRules.DFL_BINS) {
                bins[b] = map.value(side * PoseModelRules.DFL_BINS + b, row, column)
                if (bins[b] > peak) peak = bins[b]
            }
            var total = 0.0
            for (b in 0 until PoseModelRules.DFL_BINS) { bins[b] = StrictMath.exp(bins[b] - peak); total += bins[b] }
            var expected = 0.0
            for (b in 0 until PoseModelRules.DFL_BINS) expected += b.toDouble() * bins[b]
            sides[side] = expected / total
        }
        val keypoints = DoubleArray(51)
        for (k in 0 until 17) {
            keypoints[k * 3] = (map.value(65 + k * 3, row, column) * 2 + (cx - 0.5)) * s
            keypoints[k * 3 + 1] = (map.value(66 + k * 3, row, column) * 2 + (cy - 0.5)) * s
            keypoints[k * 3 + 2] = sigmoid(map.value(67 + k * 3, row, column))
        }
        people.add(DetectedPerson(Box((cx - sides[0]) * s, (cy - sides[1]) * s, (cx + sides[2]) * s, (cy + sides[3]) * s),
            score, keypoints))
    }
}

/** Greedy NMS, strongest first; suppress overlaps above POSE_IOU. */
private fun nonMaximumSuppression(candidates: List<DetectedPerson>): List<DetectedPerson> {
    val ordered = stableSorted(candidates) { a, b -> a.confidence > b.confidence }
    val kept = ArrayList<DetectedPerson>()
    for (candidate in ordered) {
        if (kept.size >= PoseModelRules.MAX_DETECTIONS) break
        if (kept.all { intersectionOverUnion(it.box, candidate.box) <= PoseModelRules.POSE_IOU }) kept.add(candidate)
    }
    return kept
}

internal fun intersectionOverUnion(a: Box, b: Box): Double {
    val width = maxOf(0.0, minOf(a.x2, b.x2) - maxOf(a.x1, b.x1))
    val height = maxOf(0.0, minOf(a.y2, b.y2) - maxOf(a.y1, b.y1))
    val intersection = width * height
    val union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - intersection
    return if (union > 0) intersection / union else 0.0
}
