// Tracks.kt  --  port of Anya2Engine/Tracks.swift (pipeline/anya2/tracks.py)
//
// Turn the two all-persons pose passes into at most FOUR player slots:
//     slot 0, 1   near side
//     slot 2, 3   far side
// Singles is just the case where slots 1 and 3 stay empty (NaN).
//
// Per pose sample, every detected person is projected onto the court and:
//   1. FILTERED     too small, outside the loose tracking zone, or too tall for
//                   where they claim to stand -> dropped      (candidates)
//   2. SIDED        near or far, by which baseline their feet are closer to
//   3. SHORTLISTED  at most two per side, chosen by how much they belong there
//   4. ASSIGNED     slots already following someone claim first, by continuity;
//                   free slots take the rest, best claim first      (assignSide)
//
// A candidate that would need to move faster than MAX_SPEED from a slot's
// last position never gets that slot.
//
// TRACKED vs ELIGIBLE: the tracking zone is deliberately loose; `eligible`
// records the user's strict rule (box x-centre inside the doubles court + 3 ft).
//
// Evidence and history: docs/anya2/NOTES.md, "tracks.py".
package com.build2launch.anya2.engine

import kotlin.math.abs
import java.lang.StrictMath.exp
import kotlin.math.sqrt

object TrackRules {
    const val MIN_H_PX = 12.0           // smaller boxes are spectators on other courts / noise
    const val X_TRACK_PAD = 6.0         // metres outside the singles lines a player may wander
    const val NEAR_BACK_M = 6.0         // ...and behind the near baseline
    const val FAR_BACK_M = 12.0         // ...and behind the far one (far projections run deep)
    const val HEIGHT_MAX_RATIO = 1.40   // observed / expected box height; normal p90 is 1.24
    const val PLAYER_HEIGHT_M = 1.75
    const val LOST_FRAMES = 60          // samples a slot keeps following an unseen player
    const val MAX_SPEED = 9.0           // m/s; faster than a sprint means a different person
    const val W_CONT = 2.0              // continuity bonus: W_CONT * exp(-distance / CONT_SCALE)
    const val CONT_SCALE = 2.0          // metres
    const val W_CONF = 0.6              // weight on detection confidence
    const val W_HOME = 1.0              // weight on closeness to the player's OWN baseline
}

object Slots {
    const val COUNT = 4
    val near = intArrayOf(0, 1)
    val far = intArrayOf(2, 3)
}

/**
 * One pose pass, as perceive writes it: up to `people` persons per sample,
 * NaN-padded, in analysis-frame pixels (960 x 540). float32, as in Python's npz files.
 */
class PoseDetections(
    val samples: Int,
    val people: Int,
    val keypoints: FloatArray,      // [samples, people, 17, 3]
    val boxes: FloatArray,          // [samples, people, 4]
    val confidences: FloatArray,    // [samples, people]
    val fps: Double,
    val stride: Int,                // source frames per pose sample
)

/**
 * The four player slots over time (`<stem>_anya2_tracks.npz`). float32, as in
 * Python: the detectors read these back and the rounding is part of the result.
 * The arrays may be longer than `samples` (spare capacity for live growth);
 * always index them by sample.
 */
class PlayerTracks(
    samples: Int,
    val fps: Double,
    val stride: Int,
    keypoints: FloatArray,      // [samples, 4, 17, 3]
    boxes: FloatArray,          // [samples, 4, 4]
    court: FloatArray,          // [samples, 4, 2] ground point, court metres
    eligible: BooleanArray,     // [samples, 4]
) {
    var samples: Int = samples
        private set
    var keypoints: FloatArray = keypoints
        private set
    var boxes: FloatArray = boxes
        private set
    var court: FloatArray = court
        private set
    var eligible: BooleanArray = eligible
        private set

    companion object {
        fun empty(samples: Int, fps: Double, stride: Int) = PlayerTracks(
            samples, fps, stride,
            FloatArray(samples * Slots.COUNT * 51) { Float.NaN },
            FloatArray(samples * Slots.COUNT * 4) { Float.NaN },
            FloatArray(samples * Slots.COUNT * 2) { Float.NaN },
            BooleanArray(samples * Slots.COUNT))
    }

    val durationSeconds: Double get() = samples.toDouble() / fps

    /** Grow by one sample with all four slots empty. */
    internal fun appendEmptySample() {
        val needed = (samples + 1) * Slots.COUNT
        if (eligible.size < needed) {
            val capacity = maxOf(needed, eligible.size * 2, 64 * Slots.COUNT)
            keypoints = grow(keypoints, capacity * 51)
            boxes = grow(boxes, capacity * 4)
            court = grow(court, capacity * 2)
            eligible = eligible.copyOf(capacity)
        }
        samples += 1
    }

    private fun grow(a: FloatArray, size: Int): FloatArray {
        val out = a.copyOf(size)
        java.util.Arrays.fill(out, a.size, size, Float.NaN)
        return out
    }

    /** The samples in [from, until), as a PlayerTracks of their own. */
    fun slice(from: Int, until: Int): PlayerTracks {
        val s = Slots.COUNT
        return PlayerTracks(until - from, fps, stride,
            keypoints.copyOfRange(from * s * 51, until * s * 51),
            boxes.copyOfRange(from * s * 4, until * s * 4),
            court.copyOfRange(from * s * 2, until * s * 2),
            eligible.copyOfRange(from * s, until * s))
    }

    /** One slot's keypoints, 51 columns per sample, widened to Double. */
    fun keypoints(slot: Int): SampleTable {
        val values = DoubleArray(samples * 51)
        for (i in 0 until samples) {
            val source = (i * Slots.COUNT + slot) * 51
            for (c in 0 until 51) values[i * 51 + c] = keypoints[source + c].toDouble()
        }
        return SampleTable(samples, 51, values)
    }

    /** One slot's boxes, 4 columns per sample, widened to Double. */
    fun boxes(slot: Int): SampleTable {
        val values = DoubleArray(samples * 4)
        for (i in 0 until samples) for (c in 0 until 4) values[i * 4 + c] = boxes[(i * Slots.COUNT + slot) * 4 + c].toDouble()
        return SampleTable(samples, 4, values)
    }

    /** One slot's court x (axis 0) or y (axis 1) over time. */
    fun court(slot: Int, axis: Int): DoubleArray =
        DoubleArray(samples) { court[(it * Slots.COUNT + slot) * 2 + axis].toDouble() }

    fun eligible(slot: Int): BooleanArray = BooleanArray(samples) { eligible[it * Slots.COUNT + slot] }

    /** Whether the slot ever held anyone. */
    fun wasTracked(slot: Int): Boolean = (0 until samples).any { boxes[(it * Slots.COUNT + slot) * 4].isFinite() }
}

/** One player slot: where it last saw its player, and how long ago. */
internal class PlayerSlot {
    var court: Point2? = null           // last position, court metres
    var since = 1_000_000_000           // samples since last seen

    /** Following someone recently enough to use continuity. */
    val anchored: Boolean get() = court != null && since <= TrackRules.LOST_FRAMES

    fun miss() { since += 1 }           // the last position is KEPT as a re-acquisition hint
    fun hit(position: Point2) { court = position; since = 1 }
}

private class Candidate(
    val person: Int, val court: Point2, val confidence: Double, val heightPx: Double, val homeness: Double,
)

internal enum class Side { NEAR, FAR }

/**
 * Everyone both pose passes found in ONE pose sample, pooled: side is decided
 * by the court, never by which pass found a person. The arrays are this
 * sample's rows only.
 */
class PooledSample(
    val people: Int,
    val keypoints: FloatArray,      // [people, 17, 3]
    val boxes: FloatArray,          // [people, 4]
    val confidences: FloatArray,    // [people]
) {
    companion object {
        /** The near pass's people first, then the far pass's, as Python concatenates them. */
        fun of(near: PoseDetections, far: PoseDetections?, sample: Int): PooledSample {
            fun rows(a: FloatArray, pass: PoseDetections, width: Int) =
                a.copyOfRange(sample * pass.people * width, (sample + 1) * pass.people * width)
            if (far == null) {
                return PooledSample(near.people, rows(near.keypoints, near, 51), rows(near.boxes, near, 4),
                    rows(near.confidences, near, 1))
            }
            return PooledSample(near.people + far.people,
                rows(near.keypoints, near, 51) + rows(far.keypoints, far, 51),
                rows(near.boxes, near, 4) + rows(far.boxes, far, 4),
                rows(near.confidences, near, 1) + rows(far.confidences, far, 1))
        }
    }
}

/**
 * Builds the four player slots one pose sample at a time (tracks.build's loop).
 * The batch `buildTracks` and the live pipeline both use it, so they cannot drift apart.
 */
class TrackBuilder(fps: Double, stride: Int, private val geometry: Geometry) {
    val tracks: PlayerTracks = PlayerTracks.empty(0, fps, stride)
    private val slotsBySide = mapOf(
        Side.NEAR to listOf(PlayerSlot(), PlayerSlot()),
        Side.FAR to listOf(PlayerSlot(), PlayerSlot()))

    /** Assign the next pose sample's people to the slots. */
    fun add(sample: PooledSample) {
        val index = tracks.samples
        tracks.appendEmptySample()
        val sourceFrame = index * tracks.stride
        val bySide = candidates(sample, geometry.homography(sourceFrame), geometry.inverseHomography(sourceFrame))
        for (side in listOf(Side.NEAR, Side.FAR)) {
            val slots = slotsBySide.getValue(side)
            val slotIDs = if (side == Side.NEAR) Slots.near else Slots.far
            val shortlisted = shortlist(bySide.getValue(side), slots, tracks.fps)
            val chosen = if (shortlisted.isEmpty()) emptyMap() else assignSide(shortlisted, slots, tracks.fps)
            for (localIndex in slots.indices) {
                val candidateIndex = chosen[localIndex]
                if (candidateIndex == null) { slots[localIndex].miss(); continue }
                val candidate = shortlisted[candidateIndex]
                val target = index * Slots.COUNT + slotIDs[localIndex]
                val keypointStart = candidate.person * 51
                val boxStart = candidate.person * 4
                for (c in 0 until 51) tracks.keypoints[target * 51 + c] = sample.keypoints[keypointStart + c]
                for (c in 0 until 4) tracks.boxes[target * 4 + c] = sample.boxes[boxStart + c]
                tracks.court[target * 2] = candidate.court.x.toFloat()
                tracks.court[target * 2 + 1] = candidate.court.y.toFloat()
                tracks.eligible[target] = Court.inBounds(candidate.court.x)
                slots[localIndex].hit(candidate.court)
            }
        }
    }
}

/** Build the four player slots from the near and far pose passes (tracks.build). */
fun buildTracks(near: PoseDetections, far: PoseDetections?, geometry: Geometry): PlayerTracks {
    if (far != null) {
        require(abs(near.samples - far.samples) <= 2 && abs(near.fps - far.fps) <= 0.01) {
            "near and far pose passes are not on the same timeline"
        }
    }
    val builder = TrackBuilder(near.fps, near.stride, geometry)
    for (sample in 0 until minOf(near.samples, far?.samples ?: near.samples)) {
        builder.add(PooledSample.of(near, far, sample))
    }
    return builder.tracks
}

/** Every person in this sample who may be tracked, split by side. */
private fun candidates(sample: PooledSample, homography: Homography, inverse: Homography): Map<Side, List<Candidate>> {
    val near = ArrayList<Candidate>()
    val far = ArrayList<Candidate>()
    for (person in 0 until sample.people) {
        val confidence = sample.confidences[person].toDouble()
        if (!confidence.isFinite()) continue
        val b = person * 4
        val x1 = sample.boxes[b].toDouble(); val y1 = sample.boxes[b + 1].toDouble()
        val x2 = sample.boxes[b + 2].toDouble(); val y2 = sample.boxes[b + 3].toDouble()
        // float32 subtraction, as Python's `float(box[3] - box[1])` on a float32 row.
        val heightPx = (sample.boxes[b + 3] - sample.boxes[b + 1]).toDouble()
        if (!(heightPx.isFinite() && heightPx >= TrackRules.MIN_H_PX)) continue
        val position = Court.project(homography, Box(x1, y1, x2, y2))
        val side = if (Court.isNear(position.y)) Side.NEAR else Side.FAR
        if (!(isTrackable(position, side) && isHeightPlausible(heightPx, position.y, inverse))) continue
        (if (side == Side.NEAR) near else far).add(
            Candidate(person, position, confidence, heightPx, homeness(position.y, side)))
    }
    return mapOf(Side.NEAR to near, Side.FAR to far)
}

/** Inside the loose tracking zone for this side. NaN -> false. */
private fun isTrackable(p: Point2, side: Side): Boolean {
    if (!(p.x.isFinite() && p.y.isFinite())) return false
    if (!(-TrackRules.X_TRACK_PAD <= p.x && p.x <= Court.COURT_W + TrackRules.X_TRACK_PAD)) return false
    return when (side) {
        Side.NEAR -> -TrackRules.NEAR_BACK_M <= p.y && p.y < Court.MID_Y
        Side.FAR -> Court.MID_Y <= p.y && p.y <= Court.COURT_L + TrackRules.FAR_BACK_M
    }
}

/** False only when the box is too TALL for its projected depth. Unknown depth passes. */
private fun isHeightPlausible(heightPx: Double, courtY: Double, inverse: Homography): Boolean {
    if (!(heightPx.isFinite() && courtY.isFinite())) return true
    val expectedPx = TrackRules.PLAYER_HEIGHT_M * pixelsPerMetre(inverse, courtY)
    if (expectedPx < 1) return true
    return heightPx <= TrackRules.HEIGHT_MAX_RATIO * expectedPx
}

/** Image px per court metre at depth `courtY`, from the court's width there. */
fun pixelsPerMetre(inverse: Homography, courtY: Double): Double {
    val left = inverse.apply(0.0, courtY)
    val right = inverse.apply(Court.COURT_W, courtY)
    val dx = right.x - left.x
    val dy = right.y - left.y
    return sqrt(dx * dx + dy * dy) / Court.COURT_W
}

/** 1.0 on the side's own baseline (or deeper), 0.0 at mid-court. NaN -> 0. */
private fun homeness(courtY: Double, side: Side): Double {
    if (!courtY.isFinite()) return 0.0
    return when (side) {
        Side.NEAR -> clip(1 - courtY / Court.MID_Y, 0.0, 1.0)
        Side.FAR -> clip((courtY - Court.MID_Y) / (Court.COURT_L - Court.MID_Y), 0.0, 1.0)
    }
}

private fun distanceMetres(a: Point2, b: Point2): Double {
    val dx = a.x - b.x
    val dy = a.y - b.y
    return sqrt(dx * dx + dy * dy)
}

/** Would reaching this distance from the slot's last position exceed MAX_SPEED? */
private fun isTooFast(distance: Double, slot: PlayerSlot, fps: Double): Boolean =
    distance / maxOf(slot.since, 1).toDouble() * fps > TrackRules.MAX_SPEED

/** Keep at most `slots.size` candidates: the ones that most BELONG on this side. */
private fun shortlist(candidates: List<Candidate>, slots: List<PlayerSlot>, fps: Double): List<Candidate> {
    if (candidates.size <= slots.size) return candidates
    val scored = candidates.map { candidate ->
        var continuity = 0.0
        for (slot in slots) {
            if (!slot.anchored) continue
            val d = distanceMetres(candidate.court, slot.court!!)
            if (isTooFast(d, slot, fps)) continue
            continuity = smax(continuity, TrackRules.W_CONT * exp(-d / TrackRules.CONT_SCALE))
        }
        val belonging = TrackRules.W_HOME * candidate.homeness + TrackRules.W_CONF * candidate.confidence + continuity
        Pair(belonging, candidate)
    }
    return stableSorted(scored) { a, b -> a.first > b.first }.take(slots.size).map { it.second }
}

/** Swift/Python tuple ordering on (Double, Int, Int) using `<` and `==` (so -0.0 == 0.0). */
private fun tupleLess(a0: Double, a1: Int, a2: Int, b0: Double, b1: Int, b2: Int): Boolean {
    if (a0 != b0) return a0 < b0
    if (a1 != b1) return a1 < b1
    return a2 < b2
}

/**
 * Assign candidates to this side's slots; returns {slot index: candidate index}.
 *   1. Anchored slots claim first, closest candidate first.
 *   2. Free slots take what is left, strongest claim (conf + home) first; each
 *      goes to the free slot whose stale last position is nearest.
 */
private fun assignSide(candidates: List<Candidate>, slots: List<PlayerSlot>, fps: Double): Map<Int, Int> {
    val chosen = HashMap<Int, Int>()
    val taken = HashSet<Int>()

    data class Pairing(val score: Double, val slot: Int, val candidate: Int)
    val continuityPairs = ArrayList<Pairing>()
    for ((slotIndex, slot) in slots.withIndex()) {
        if (!slot.anchored) continue
        for ((candidateIndex, candidate) in candidates.withIndex()) {
            val d = distanceMetres(candidate.court, slot.court!!)
            if (isTooFast(d, slot, fps)) continue
            continuityPairs.add(Pairing(-TrackRules.W_CONT * exp(-d / TrackRules.CONT_SCALE), slotIndex, candidateIndex))
        }
    }
    // Python sorts the (score, slot, candidate) tuples: ties fall to slot, then candidate.
    val sortedPairs = stableSorted(continuityPairs) { a, b -> tupleLess(a.score, a.slot, a.candidate, b.score, b.slot, b.candidate) }
    for (pair in sortedPairs) {
        if (chosen[pair.slot] != null || taken.contains(pair.candidate)) continue
        chosen[pair.slot] = pair.candidate
        taken.add(pair.candidate)
    }

    val freeSlots = slots.indices.filter { chosen[it] == null }.toMutableList()
    if (freeSlots.isEmpty()) return chosen
    val claims = candidates.indices
        .filter { !taken.contains(it) }
        .map { Pair(-(TrackRules.W_CONF * candidates[it].confidence + TrackRules.W_HOME * candidates[it].homeness), it) }
    val sortedClaims = stableSorted(claims) { a, b -> tupleLess(a.first, a.second, 0, b.first, b.second, 0) }
    for ((_, candidateIndex) in sortedClaims) {
        if (freeSlots.isEmpty()) break
        val position = candidates[candidateIndex].court
        fun distanceTo(slotIndex: Int) = slots[slotIndex].court?.let { distanceMetres(position, it) } ?: Double.POSITIVE_INFINITY
        // Swift's min(by:) keeps the first minimum.
        var slotIndex = freeSlots[0]
        for (s in freeSlots.drop(1)) {
            if (tupleLess(distanceTo(s), s, 0, distanceTo(slotIndex), slotIndex, 0)) slotIndex = s
        }
        freeSlots.remove(slotIndex)
        chosen[slotIndex] = candidateIndex
        taken.add(candidateIndex)
    }
    return chosen
}
