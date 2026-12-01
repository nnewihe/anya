// Orchestrator.kt  --  port of Anya2Engine/Orchestrator.swift (pipeline/anya2/orchestrator.py)
//
// Turns the three detectors' events into the reel. THE REEL IS BUILT FROM
// SERVES, and ends only trim: serves are found far more reliably than ends,
// so every serve becomes a segment whether or not its end was seen.
//
// The recipe (numbers match buildReel below and the Python):
//    1 merge the near and far serve streams
//    2 drop serves struck while a point was already live
//    3 fold starts that are too close together to be two points
//    4 rule 1: a far serve's toss evidence moves its confidence
//    5 rule 2: a far serve surrounded by near serves is suspect
//    6 relabel sides so service games are at least 3 points long
//    7 note which half of the court each serve came from
//    8 give every start an end (detected, or estimated from this clip)
//    9 flag where deuce/ad alternation suggests a missed point
//   10 smooth: clamp, split overlaps, join near neighbours, drop flashes
//   11 add segments for long live play that no serve explained
//   12 smooth again
//
// Evidence and history: docs/anya2/NOTES.md, "orchestrator.py".
package com.build2launch.anya2.engine

import java.util.Locale
import kotlin.math.abs

@Suppress("PropertyName")
data class ReelConfig(
    // 1, 3: merging the serve streams
    var merge_window_s: Double = 2.5,      // near + far firing this close = one serve
    var min_point_gap_s: Double = 8.0,     // two starts closer than this = one point
    // 6: service runs
    var min_service_run: Int = 3,          // shortest service game (except first/last)
    var enforce_runs: Boolean = true,
    var drop_side_conflicts: Boolean = false,   // tested and rejected; keep false
    // 8: pairing serves with ends
    var min_point_s: Double = 2.5,         // an end sooner than this is the serve itself
    var max_point_s: Double = 40.0,        // an end later than this belongs to something else
    var default_point_s: Double = 9.0,     // assumed point length with < 3 detected ends
    var est_duration_pct: Double = 85.0,   // else: this percentile of the clip's own
    var est_duration_pad_s: Double = 1.5,  //   detected point lengths, plus this
    var next_start_guard_s: Double = 4.0,  // a segment's end stays this far before the next serve
    // 10: smoothing (pre/post roll is the biggest lever on what survives)
    var pre_roll_s: Double = 1.5,          // footage kept before the serve (QUIRKS #5)
    var post_roll_s: Double = 1.0,         // ...and after the end
    var merge_gap_s: Double = 6.0,         // segments closer than this are joined
    var min_segment_s: Double = 4.0,       // shorter segments are dropped (or padded)
    // 1, 8: extra thresholds on incoming events (0 = take all)
    var near_threshold: Double = 0.0,
    var far_threshold: Double = 0.0,
    var end_threshold: Double = 0.0,
    var use_near: Boolean = true,
    var use_far: Boolean = true,
    var use_end: Boolean = true,
    // 2: in-rally suppression
    var live_gate_far: Double = 0.8,       // drop a far serve if the median live score
    var live_gate_near: Double = 0.0,      //   over the previous 3 s exceeds this (0 = off)
    var live_lookback_s: Double = 3.0,
    var live_smooth_s: Double? = null,     // live-score smoothing; null = PointEndRules.LIVE_SMOOTH_S
    // 11: recovering points with no serve
    var recover_live_thr: Double = 0.75,   // live score counted as "clearly playing"
    var recover_min_s: Double = 3.0,       // ...held at least this long
    // 4: rule 1, far toss evidence
    var rule1_enabled: Boolean = true,
    var toss_pose_lo: Double = 0.30,       // toss score at/below this = no support
    var toss_pose_hi: Double = 0.60,       // ...at/above this = corroborating
    var rule1_max_boost: Double = 0.15,    // most a strong toss adds to confidence
    var rule1_max_penalty: Double = 0.35,  // most a missing toss subtracts
    // 5: rule 2, far serve among near serves
    var rule2_enabled: Boolean = true,
    var rule2_neighbours: Int = 4,         // look at this many surrounding starts
    var rule2_min_near: Int = 3,           // ...penalise if at least this many are near
    var rule2_penalty: Double = 0.30,
)

class PointStart(
    var t: Double,                     // serve time, seconds
    var side: String,                  // "near" | "far" | "both"
    var p: Double,                     // detector confidence
    var track: Int?,
    var tossPose: Double? = null,      // far_serve's toss score
) {
    var detectedSide = ""              // side before step 6 relabelled it
    var sideConflict = false           // step 6 changed the side
    var courtX: Double? = null         // metres from the centre line (step 7)
    var tossCombined: Double? = null
    var confidenceAdjustment = 0.0     // rules 1 and 2 add up here
    val notes = ArrayList<String>()

    /** Confidence after rules 1 and 2, clipped to [0, 1]. */
    val adjustedP: Double get() = smin(1.0, smax(0.0, p + confidenceAdjustment))
}

class Segment(
    var start: Double,                 // cut in (includes pre-roll)
    var stop: Double,                  // cut out (includes post-roll)
    var serveT: Double,
    var endT: Double,
    var side: String,
    var endSource: String,             // "detected" | "estimated" | "recovered"
    var p: Double = 0.0,
    val notes: MutableList<String> = ArrayList(),
) {
    val duration: Double get() = stop - start
}

class Reel(val starts: List<PointStart>, val segments: List<Segment>) {
    val totalSeconds: Double get() = segments.sumOf { it.duration }
}

/** The recipe. `live` is the NORMALISED live score (normaliseLiveScore). */
fun buildReel(near: List<Event>, far: List<Event>, ends: List<Event>, live: DoubleArray?, liveFPS: Double?,
              tracks: PlayerTracks?, cfg: ReelConfig = ReelConfig()): Reel {
    val duration = tracks?.durationSeconds
    var starts = mergeStarts(if (cfg.use_near) near else emptyList(), if (cfg.use_far) far else emptyList(), cfg)  // 1
    if (live != null && liveFPS != null) starts = suppressInRally(starts, live, liveFPS, cfg)                // 2
    starts = dropRapidRepeats(starts, cfg)                                                                   // 3
    // Rules 1-2 run before step 6: rule 2 reads the sides AS DETECTED.
    starts = applyTossRule(starts, cfg)                                                                      // 4
    starts = applyNeighbourRule(starts, cfg)                                                                 // 5
    starts = enforceServiceRuns(starts, cfg)                                                                 // 6
    if (tracks != null) annotateServeCourt(starts, tracks)                                                   // 7
    var segments = pairEnds(starts, if (cfg.use_end) ends else emptyList(), cfg, duration)                   // 8
    flagMissingPoints(starts, segments)                                                                      // 9
    segments = smooth(segments, cfg, duration)                                                               // 10
    segments = recoverMissed(segments, live, liveFPS, cfg, duration)                                         // 11
    segments = smooth(segments, cfg, duration)                                                               // 12
    return Reel(starts, segments)
}

// ---- Steps 1-7: one timeline of point starts

/** 1. Union of the two serve streams, sorted; serves within merge_window_s fold into the previous kept one. */
internal fun mergeStarts(near: List<Event>, far: List<Event>, cfg: ReelConfig): List<PointStart> {
    val candidates = stableSorted(
        near.filter { it.p >= cfg.near_threshold }.map { PointStart(it.t, "near", it.p, it.track) } +
            far.filter { it.p >= cfg.far_threshold }.map { PointStart(it.t, "far", it.p, it.track, it.detail["toss"]) }
    ) { a, b -> a.t < b.t }
    val merged = ArrayList<PointStart>()
    for (candidate in candidates) {
        val previous = merged.lastOrNull()
        if (previous != null && candidate.t - previous.t <= cfg.merge_window_s) {
            if (previous.side != candidate.side) previous.side = "both"
            previous.p = smax(previous.p, candidate.p)
            continue
        }
        merged.add(candidate)
    }
    return merged
}

/** 2. Drop a serve if the median live score over the preceding live_lookback_s is above its side's gate. */
internal fun suppressInRally(starts: List<PointStart>, live: DoubleArray, fps: Double, cfg: ReelConfig): List<PointStart> {
    val n = live.size
    return starts.filter { start ->
        val gate = if (start.side == "far") cfg.live_gate_far else cfg.live_gate_near
        if (!(gate > 0)) return@filter true
        val windowStart = maxOf(0, ((start.t - cfg.live_lookback_s) * fps).toInt())
        val windowStop = maxOf(windowStart + 1, minOf(n, (start.t * fps).toInt()))
        val window = if (windowStart < minOf(windowStop, n)) live.copyOfRange(windowStart, minOf(windowStop, n)) else DoubleArray(0)
        window.isEmpty() || !(median(window) > gate)
    }
}

/** 3. Starts within min_point_gap_s of the previous kept one fold into it. The FIRST is kept. */
internal fun dropRapidRepeats(starts: List<PointStart>, cfg: ReelConfig): List<PointStart> {
    val kept = ArrayList<PointStart>()
    for (start in starts) {
        val last = kept.lastOrNull()
        if (last != null && start.t - last.t < cfg.min_point_gap_s) {
            last.p = smax(last.p, start.p)
            if (last.side != start.side) last.side = "both"
            continue
        }
        kept.add(start)
    }
    return kept
}

/** Python's f"{x:+.2f}" / f"{x:.2f}". */
private fun formatted(x: Double, digits: Int, signed: Boolean = false): String {
    val text = String.format(Locale.ROOT, "%.${digits}f", pythonRound(x, digits))
    return if (signed && !text.startsWith("-")) "+$text" else text
}

/** 4. Rule 1: a far (or "both") serve's toss score moves its confidence. Never removes a start. */
internal fun applyTossRule(starts: List<PointStart>, cfg: ReelConfig): List<PointStart> {
    if (!cfg.rule1_enabled) return starts
    for (start in starts) {
        if (start.side == "near") continue
        val toss = start.tossPose ?: continue
        // -1 (no toss seen) .. +1 (clearly a toss)
        val support = 2 * clip((toss - cfg.toss_pose_lo) / smax(cfg.toss_pose_hi - cfg.toss_pose_lo, 1e-6), 0.0, 1.0) - 1
        val adjustment = if (support >= 0) cfg.rule1_max_boost * support else cfg.rule1_max_penalty * support
        start.tossCombined = pythonRound(toss, 4)
        start.confidenceAdjustment += adjustment
        start.notes.add("toss ${formatted(toss, 2)} -> ${formatted(adjustment, 2, signed = true)}")
    }
    return starts
}

/** 5. Rule 2: penalise a far serve when most of its neighbouring starts (as detected) are near serves. */
internal fun applyNeighbourRule(starts: List<PointStart>, cfg: ReelConfig): List<PointStart> {
    if (!(cfg.rule2_enabled && starts.size >= 3)) return starts
    val half = maxOf(1, cfg.rule2_neighbours / 2)
    for ((i, start) in starts.withIndex()) {
        if (start.side != "far") continue
        val neighbourSides = (maxOf(0, i - half) until minOf(starts.size, i + half + 1)).filter { it != i }.map { starts[it].side }
        if (neighbourSides.isEmpty()) continue
        val nearCount = neighbourSides.count { it == "near" }
        if (nearCount >= cfg.rule2_min_near) {
            start.confidenceAdjustment -= cfg.rule2_penalty
            start.notes.add("far serve among $nearCount/${neighbourSides.size} near neighbours " +
                "-> -${formatted(cfg.rule2_penalty, 2)}")
        }
    }
    return starts
}

/**
 * 6. Relabel sides so every service game is at least min_service_run long:
 * an exact dynamic programme over states (side, run length capped at R, still
 * in the first run). Relabelling costs 1 + confidence; "both" is free either
 * way. Ties keep the first-found state, as Python's dict iteration does.
 */
internal fun enforceServiceRuns(startsIn: List<PointStart>, cfg: ReelConfig): List<PointStart> {
    if (!(cfg.enforce_runs && startsIn.size >= 2)) return startsIn
    val sides = listOf("near", "far")
    val runCap = maxOf(1, cfg.min_service_run)
    data class State(val side: Int, val run: Int, val inFirstRun: Boolean)
    class Entry(val state: State, val cost: Double, val previous: State?)
    fun relabelCost(start: PointStart, side: String): Double =
        if (start.side == "both" || start.side == side) 0.0 else 1 + start.p
    val table = ArrayList<MutableList<Entry>>()
    table.add(sides.indices.map { Entry(State(it, 1, true), relabelCost(startsIn[0], sides[it]), null) }.toMutableList())
    for (k in 1 until startsIn.size) {
        val column = ArrayList<Entry>()
        val position = HashMap<State, Int>()
        fun offer(state: State, cost: Double, previous: State) {
            val at = position[state]
            if (at != null) {
                if (cost < column[at].cost) column[at] = Entry(state, cost, previous)
            } else {
                position[state] = column.size
                column.add(Entry(state, cost, previous))
            }
        }
        for (entry in table.last()) {
            val s = entry.state
            // Same server continues.
            offer(State(s.side, minOf(s.run + 1, runCap), s.inFirstRun), entry.cost + relabelCost(startsIn[k], sides[s.side]), s)
            // Server changes -- allowed once the run is long enough (or in the first run).
            if (s.run >= runCap || s.inFirstRun) {
                val other = 1 - s.side
                offer(State(other, 1, false), entry.cost + relabelCost(startsIn[k], sides[other]), s)
            }
        }
        table.add(column)
    }
    var best = table.last()[0]
    for (entry in table.last()) if (entry.cost < best.cost) best = entry
    var state: State? = best.state
    val labels = Array(startsIn.size) { "" }
    for (k in startsIn.size - 1 downTo 0) {
        labels[k] = sides[state!!.side]
        state = table[k].first { it.state == state }.previous
    }
    for ((i, start) in startsIn.withIndex()) {
        val side = labels[i]
        start.detectedSide = start.side
        start.sideConflict = start.side != side && start.side != "both"
        start.side = side
    }
    return if (cfg.drop_side_conflicts) startsIn.filter { !it.sideConflict } else startsIn
}

/** 7. Record court_x (metres from the centre line) of the server over the 3 s after each serve. */
internal fun annotateServeCourt(starts: List<PointStart>, tracks: PlayerTracks) {
    val n = tracks.samples
    for (start in starts) {
        val isNear = start.side == "near" || start.side == "both"
        val slots = if (isNear) Slots.near else Slots.far
        val windowStart = maxOf(0, (start.t * tracks.fps).toInt())
        val windowStop = minOf(n, ((start.t + 3) * tracks.fps).toInt())
        if (windowStop <= windowStart) continue
        var bestDeeper = 0.0
        var bestX: Double? = null
        for (slot in slots) {
            val xs = ArrayList<Double>()
            val ys = ArrayList<Double>()
            for (i in windowStart until windowStop) {
                val x = tracks.court[(i * Slots.COUNT + slot) * 2].toDouble()
                val y = tracks.court[(i * Slots.COUNT + slot) * 2 + 1].toDouble()
                if (x.isFinite() && y.isFinite()) { xs.add(x); ys.add(y) }
            }
            if (xs.isEmpty()) continue
            val depth = median(ys.toDoubleArray())
            val deeperIsLarger = if (isNear) -depth else depth
            if (bestX == null || deeperIsLarger > bestDeeper) { bestDeeper = deeperIsLarger; bestX = median(xs.toDoubleArray()) }
        }
        if (bestX != null) start.courtX = bestX - Court.COURT_W / 2
    }
}

// ---- Steps 8-9: segments

/** 8. One segment per start, always: a detected end in range, else an estimate. Two passes. */
internal fun pairEnds(starts: List<PointStart>, ends: List<Event>, cfg: ReelConfig, duration: Double?): List<Segment> {
    val endTimes = ends.filter { it.p >= cfg.end_threshold }.map { it.t }.sorted()
    val firstPass = pairOnce(starts, endTimes, cfg, duration, cfg.default_point_s)
    return pairOnce(starts, endTimes, cfg, duration, estimatePointSeconds(firstPass, cfg))
}

/** Typical point length for this clip: est_duration_pct of the detected durations + pad. */
internal fun estimatePointSeconds(segments: List<Segment>, cfg: ReelConfig): Double {
    val detected = segments.filter { it.endSource == "detected" && it.endT > it.serveT }.map { it.endT - it.serveT }
    if (detected.size < 3) return cfg.default_point_s
    return percentile(detected.toDoubleArray(), cfg.est_duration_pct) + cfg.est_duration_pad_s
}

private fun pairOnce(starts: List<PointStart>, endTimes: List<Double>, cfg: ReelConfig,
                     duration: Double?, assumedPointSeconds: Double): List<Segment> =
    starts.mapIndexed { i, start ->
        val nextServe = if (i + 1 < starts.size) starts[i + 1].t else null
        val earliest = start.t + cfg.min_point_s
        var latest = start.t + cfg.max_point_s
        if (nextServe != null) latest = smin(latest, nextServe - cfg.next_start_guard_s)
        var end: Double? = null
        var source = ""
        if (endTimes.isNotEmpty() && latest > earliest) {
            val found = endTimes.firstOrNull { it >= earliest && it <= latest }
            if (found != null) { end = found; source = "detected" }
        }
        if (end == null) {
            var estimate = start.t + assumedPointSeconds
            if (nextServe != null) estimate = smin(estimate, nextServe - cfg.next_start_guard_s)
            end = smax(earliest, estimate); source = "estimated"
            if (duration != null) end = smin(end, duration - 0.1)
        }
        Segment(start.t - cfg.pre_roll_s, end + cfg.post_roll_s, start.t, end, start.side, source, start.p)
    }

/** 9. Note (only) where two consecutive same-side serves came from the same half of the court. */
internal fun flagMissingPoints(starts: List<PointStart>, segments: List<Segment>) {
    for (i in 1 until maxOf(starts.size, 1)) {
        val previous = starts[i - 1]
        val current = starts[i]
        if (previous.side != current.side) continue
        val a = previous.courtX ?: continue
        val b = current.courtX ?: continue
        if (abs(a) < 0.35 || abs(b) < 0.35) continue   // too near the centre mark to call
        if (Math.signum(a) == Math.signum(b)) segments[i].notes.add("same-court-as-previous: a point may be missing here")
    }
}

// ---- Steps 10-12: making it watchable

/**
 * 10/12. Three passes, in order:
 *   a. clamp to the clip; split any overlap down the middle
 *   b. join segments whose gap is <= merge_gap_s
 *   c. drop segments shorter than min_segment_s, unless they hold a detected
 *      end -- those are padded to the minimum instead
 */
internal fun smooth(segmentsIn: List<Segment>, cfg: ReelConfig, duration: Double?): List<Segment> {
    if (segmentsIn.isEmpty()) return emptyList()
    val segments = stableSorted(segmentsIn) { a, b -> a.start < b.start }
    for (s in segments) {
        s.start = smax(0.0, s.start)
        if (duration != null) s.stop = smin(s.stop, duration)
        if (s.stop <= s.start) s.stop = s.start + cfg.min_segment_s
    }
    for (i in 0 until segments.size - 1) {
        val a = segments[i]
        val b = segments[i + 1]
        if (!(b.start < a.stop)) continue
        val middle = 0.5 * (a.stop + b.start)
        a.stop = middle; b.start = middle
    }
    val joined = arrayListOf(segments[0])
    for (s in segments.drop(1)) {
        val previous = joined.last()
        if (s.start - previous.stop <= cfg.merge_gap_s) {
            previous.stop = smax(previous.stop, s.stop)
            previous.endT = s.endT
            previous.notes.add("joined with the point at ${formatted(s.serveT, 0)}s")
            if (previous.side != s.side) previous.side = "both"
            continue
        }
        joined.add(s)
    }
    return joined.filter { s ->
        if (!(s.duration < cfg.min_segment_s)) return@filter true
        if (s.endSource == "detected") { s.stop = s.start + cfg.min_segment_s; return@filter true }
        false
    }
}

/** 11. Add a segment for every long run of clearly-live play that no segment covers ("recovered"). */
internal fun recoverMissed(segments: List<Segment>, live: DoubleArray?, fps: Double?, cfg: ReelConfig,
                           duration: Double?): List<Segment> {
    if (live == null || fps == null || !(fps > 0)) return segments
    val n = live.size
    val covered = BooleanArray(n)
    for (s in segments) {
        val a = maxOf(0, (s.start * fps).toInt())
        val b = minOf(n, (s.stop * fps).toInt())
        for (i in a until b) covered[i] = true
    }
    val minimumSamples = maxOf(1, (cfg.recover_min_s * fps).toInt())
    val added = ArrayList<Segment>()
    for (run in trueRuns(BooleanArray(n) { live[it] >= cfg.recover_live_thr && !covered[it] })) {
        if (run.stop - run.start < minimumSamples) continue
        val t0 = run.start.toDouble() / fps
        val t1 = run.stop.toDouble() / fps
        val segment = Segment(smax(0.0, t0 - cfg.pre_roll_s), t1 + cfg.post_roll_s, t0, t1, "unknown", "recovered",
            notes = arrayListOf("recovered from live play; no serve was detected"))
        if (duration != null) segment.stop = smin(segment.stop, duration)
        added.add(segment)
    }
    return stableSorted(segments + added) { a, b -> a.start < b.start }
}
