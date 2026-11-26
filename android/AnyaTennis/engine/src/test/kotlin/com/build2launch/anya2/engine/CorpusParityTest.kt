// Parity against main's Python pipeline on the real corpus clips -- the same
// checks, tolerances and fixtures as ios/AnyaTennis CorpusParityTests.
//
// Needs the replay export (ios/AnyaTennis/tools/export_replay.py). Point
// ANYA2_REPLAY at its output directory; without it these tests are skipped.
package com.build2launch.anya2.engine

import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.double
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

class CorpusParityTest {
    @Test fun homographyMatchesOpenCV() {
        for (clip in corpusClips()) {
            val python = clip.meta.homography ?: continue
            // To 1e-12 relative, not bit-exact: OpenCV's compiled LU fuses some multiply-adds.
            assertSame(clip.geometry.referenceHomography.m, python.toDoubleArray(), "${clip.meta.clip} homography", 1e-12)
        }
    }

    @Test fun tracksMatchPython() {
        for (clip in corpusClips()) {
            val tracks = buildTracks(clip.poseDetections("near"), clip.poseDetections("far"), clip.geometry)
            val s = tracks.samples * Slots.COUNT
            assertSame(tracks.boxes.copyOf(s * 4), clip.referenceFloat32("tracks.boxes"), "${clip.meta.clip} boxes")
            assertSame(tracks.keypoints.copyOf(s * 51), clip.referenceFloat32("tracks.keypoints"), "${clip.meta.clip} keypoints")
            assertSame(tracks.court.copyOf(s * 2), clip.referenceFloat32("tracks.court"), "${clip.meta.clip} court")
            val want = clip.referenceBool("tracks.eligible")
            val diffs = (0 until minOf(s, want.size)).filter { tracks.eligible[it] != want[it] }
            assertEquals(want.size, s, "${clip.meta.clip} eligible length")
            assertEquals(0, diffs.size, "${clip.meta.clip} eligible: ${diffs.size} of ${want.size} differ, first at ${diffs.take(5)}")
        }
    }

    @Test fun endSignalsMatchPython() {
        val model = WalkingModel.bundled()
        for (clip in corpusClips()) {
            val tracks = buildTracks(clip.poseDetections("near"), clip.poseDetections("far"), clip.geometry)
            val signals = computeEndSignals(tracks, clip.geometry.referenceHomography, model)
            assertSame(signals.walkingProbability, clip.referenceFloat64("walking.probability"),
                "${clip.meta.clip} walking probability", 1e-6)
            for (name in NearEndRules.SIGNAL_NAMES) {
                val want = clip.referenceFloat32("near_end.$name")
                assertSame(signals.nearEnd.getValue(name), DoubleArray(want.size) { want[it].toDouble() },
                    "${clip.meta.clip} near_end $name", 1e-6)
            }
        }
    }

    /** Stages 5-8 end to end: every detector's events and the final reel. */
    @Test fun batchMatchesPython() {
        val model = WalkingModel.bundled()
        for (clip in corpusClips()) {
            val result = runBatch(clip.poseDetections("near"), clip.poseDetections("far"), clip.geometry, model)
            val reference = clip.referenceJSON()
            val name = clip.meta.clip
            assertSame(result.live, clip.referenceFloat64("orchestrator.live"), "$name live score", 1e-9)
            assertEvents(result.nearServes, reference.getValue("near_serve").jsonArray, "$name near serves")
            assertEvents(result.farServes, reference.getValue("far_serve").jsonArray, "$name far serves")
            assertEvents(result.pointEnds, reference.getValue("point_end").jsonArray, "$name point ends")
            val wantSegments = reference.getValue("reel").jsonObject.getValue("segments").jsonArray
            assertEquals(wantSegments.size, result.reel.segments.size, "$name segment count")
            for ((got, wantElement) in result.reel.segments.zip(wantSegments)) {
                val want = wantElement.jsonObject
                for ((value, key) in listOf(got.start to "start", got.stop to "stop", got.serveT to "serve_t", got.endT to "end_t")) {
                    assertEquals(want.getValue(key).jsonPrimitive.double, value, 1e-9, "$name segment $key")
                }
                assertEquals(want.getValue("side").jsonPrimitive.content, got.side, "$name segment side")
                assertEquals(want.getValue("end_source").jsonPrimitive.content, got.endSource, "$name segment end source")
                assertEquals(want.getValue("notes").jsonArray.map { it.jsonPrimitive.content }, got.notes.toList(), "$name segment notes")
            }
        }
    }

    private fun assertEvents(got: List<Event>, want: JsonArray, label: String) {
        assertEquals(want.size, got.size, "$label: count")
        for ((g, wElement) in got.zip(want)) {
            val w = wElement.jsonObject
            assertEquals(w.getValue("t").jsonPrimitive.double, g.t, 1e-9, "$label t")
            assertTrue(abs(w.getValue("p").jsonPrimitive.double - g.p) <= 1e-12, "$label p at ${g.t}")
            val track = w["track"]
            assertEquals(if (track == null || track is JsonNull) null else track.jsonPrimitive.int, g.track, "$label track at ${g.t}")
            val toss = (w.getValue("detail") as JsonObject)["toss"]?.jsonPrimitive?.doubleOrNull
            if (toss != null) {
                assertEquals(toss, g.detail["toss"] ?: Double.NaN, 1e-12, "$label toss at ${g.t}")
            }
        }
    }
}
