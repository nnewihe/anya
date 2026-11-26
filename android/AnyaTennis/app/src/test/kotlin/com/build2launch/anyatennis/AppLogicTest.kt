// The app's pure rules, on the JVM: where parts start on the timeline, how the
// reel's timeline segments map onto part files, and what a manifest may hold.
package com.build2launch.anyatennis

import com.build2launch.anyatennis.app.MatchController
import com.build2launch.anyatennis.output.ReelExporter
import com.build2launch.anyatennis.storage.MatchManifest
import kotlinx.serialization.json.Json
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class AppLogicTest {
    private val id = "3f2a6a52-4c1e-4b8e-9a51-0c6f3f0d2a11"
    private fun part(first: Int, count: Int, n: Int = 1) = MatchManifest.Part(MatchManifest.partFile(n), first, count, "2026-11-26T12:00:00Z")
    private fun manifest() = MatchManifest(
        id = id, createdAt = "2026-11-26T12:00:00Z", state = MatchManifest.State.paused,
        sourceWidth = 3840, sourceHeight = 2160, sourceFPS = 30.0,
        courtCorners = listOf(MatchManifest.Point(100.0, 400.0), MatchManifest.Point(860.0, 400.0),
            MatchManifest.Point(600.0, 120.0), MatchManifest.Point(360.0, 120.0)),
        band = MatchManifest.Band(1000, 100, 2800, 600),
        parts = listOf(part(0, 900)),
        segments = listOf(MatchManifest.Segment(1, 0, 30, MatchManifest.nearFile(1), MatchManifest.farFile(1))),
    )

    @Test
    fun nextPartStartsOnTheSharedGrid() {
        // 30 fps: pose stride 2, camera step 6 -> grid lcm(6, 2) = 6.
        assertEquals(0, MatchController.nextPartStart(emptyList(), 6))
        assertEquals(906, MatchController.nextPartStart(listOf(part(0, 901)), 6))
        assertEquals(900, MatchController.nextPartStart(listOf(part(0, 900)), 6))
    }

    @Test
    fun reelPiecesSplitAtTheSeamBetweenParts() {
        val parts = listOf(part(0, 300), part(306, 300, 2))   // 0-10 s, then 10.2-20.2 s
        val pieces = ReelExporter.pieces(listOf(Pair(8.0, 12.0), Pair(15.0, 16.0)), parts, 30.0)
        assertEquals(3, pieces.size)
        assertEquals(listOf(0, 1, 1), pieces.map { it.part })
        assertEquals(8.0, pieces[0].start, 1e-9); assertEquals(10.0, pieces[0].end, 1e-9)
        assertEquals(0.0, pieces[1].start, 1e-9); assertEquals(12.0 - 10.2, pieces[1].end, 1e-9)
        assertEquals(15.0 - 10.2, pieces[2].start, 1e-9)
    }

    @Test
    fun manifestRoundTripsAndValidates() {
        val json = Json { encodeDefaults = true }
        val text = json.encodeToString(MatchManifest.serializer(), manifest())
        val back = Json { ignoreUnknownKeys = true }.decodeFromString(MatchManifest.serializer(), text)
        assertEquals(manifest(), back.validated(id))
    }

    @Test
    fun manifestRefusesWhatTheAppNeverWrites() {
        assertThrows(MatchManifest.Invalid::class.java) { manifest().validated("other-folder") }
        assertThrows(MatchManifest.Invalid::class.java) {
            manifest().copy(parts = listOf(MatchManifest.Part("../../evil.mp4", 0, 1, "2026-11-26T12:00:00Z"))).validated(id)
        }
        assertThrows(MatchManifest.Invalid::class.java) {
            manifest().copy(upload = MatchManifest.Upload(sessionURL = "https://example.com/x")).validated(id)
        }
        assertThrows(MatchManifest.Invalid::class.java) { manifest().copy(sourceFPS = Double.NaN).validated(id) }
    }
}
