// The app's pure rules, on the JVM: where parts start on the timeline, how the
// reel's timeline segments map onto part files, what a manifest may hold, and
// the settings (recording sizes, court timing).
package com.build2launch.anyatennis

import com.build2launch.anya2.engine.FarBand
import com.build2launch.anya2.engine.Homography
import com.build2launch.anya2.engine.Point2
import com.build2launch.anyatennis.app.CourtTiming
import com.build2launch.anyatennis.app.MatchController
import com.build2launch.anyatennis.capture.CaptureResolution
import com.build2launch.anyatennis.output.ReelExporter
import com.build2launch.anyatennis.storage.MatchManifest
import kotlinx.serialization.json.Json
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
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

    private fun bytes(vararg b: Int) = ByteArray(b.size) { b[it].toByte() }

    @Test
    fun keyFramesAreFoundInAnnexBSamplesWithInBandParameterSets() {
        // The emulator's master, as MediaExtractor hands it out: start codes,
        // then VPS (0x40), SPS (0x42), PPS (0x44) and a CRA picture (0x2a).
        // The old length-prefix walk stopped after the VPS: no key frames, empty reel.
        val keyAnnexB = bytes(0, 0, 0, 1, 0x40, 0x01, 0x0c, 0x01, 0xff, 0xff,
            0, 0, 0, 1, 0x42, 0x01, 0x01, 0x01, 0x40,
            0, 0, 0, 1, 0x44, 0x01, 0xc0, 0x18,
            0, 0, 0, 1, 0x2a, 0x01, 0xac, 0x3b, 0x17)
        val deltaAnnexB = bytes(0, 0, 0, 1, 0x02, 0x01, 0xd0, 0xca, 0x11, 0x22)
        assertTrue(ReelExporter.isKeyFrame(keyAnnexB, hevc = true))
        assertFalse(ReelExporter.isKeyFrame(deltaAnnexB, hevc = true))
        // 3-byte start codes between NAL units.
        assertTrue(ReelExporter.isKeyFrame(bytes(0, 0, 0, 1, 0x40, 0x01, 0x0c, 0, 0, 1, 0x26, 0x01, 0xaf), hevc = true))
        // AVC: SPS, PPS, IDR.
        assertTrue(ReelExporter.isKeyFrame(bytes(0, 0, 0, 1, 0x67, 0x42, 0, 0, 0, 1, 0x68, 0xce, 0, 0, 0, 1, 0x65, 0x88), hevc = false))
        assertFalse(ReelExporter.isKeyFrame(bytes(0, 0, 0, 1, 0x41, 0x9a, 0x02), hevc = false))
    }

    @Test
    fun keyFramesAreStillFoundInLengthPrefixedSamples() {
        val key = bytes(0, 0, 0, 3, 0x40, 0x01, 0x0c, 0, 0, 0, 3, 0x26, 0x01, 0xaf)
        val delta = bytes(0, 0, 1, 0x00, 0x02, 0x01) + ByteArray(254)   // 256-byte TRAIL_R: opens 00 00 01
        assertTrue(ReelExporter.isKeyFrame(key, hevc = true))
        assertFalse(ReelExporter.isKeyFrame(delta, hevc = true))
    }

    @Test
    fun anEmptyReelIsAFailureNotSuccess() {
        assertThrows(java.io.IOException::class.java) { ReelExporter.checkNotEmpty(0, 0) }
        assertThrows(java.io.IOException::class.java) { ReelExporter.checkNotEmpty(1, 0) }
        ReelExporter.checkNotEmpty(300, 10_000_000)
    }

    @Test
    fun manifestRoundTripsAndValidates() {
        val json = Json { encodeDefaults = true }
        val text = json.encodeToString(MatchManifest.serializer(), manifest())
        val back = Json { ignoreUnknownKeys = true }.decodeFromString(MatchManifest.serializer(), text)
        assertEquals(manifest(), back.validated(id))
    }

    @Test
    fun manifestAcceptsEveryWaitingReasonTheAppWrites() {
        // A reason missing here made the match fail to load and vanish from My matches ("verify", 0.2.6).
        for (why in listOf("signIn", "premium", "network", "verify")) {
            val waiting = manifest().copy(state = MatchManifest.State.failed, waiting = why)
            assertEquals(waiting, waiting.validated(id))
        }
        assertThrows(MatchManifest.Invalid::class.java) { manifest().copy(waiting = "somethingElse").validated(id) }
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

    @Test
    fun resolutionsMapToSizeAndBitRate() {
        assertEquals(listOf(3840, 2160, 25_000_000), CaptureResolution.UHD_4K.let { listOf(it.width, it.height, it.masterBitRate) })
        assertEquals(listOf(1920, 1080, 10_000_000), CaptureResolution.FHD_1080.let { listOf(it.width, it.height, it.masterBitRate) })
        assertEquals(10_000_000_000L, CaptureResolution.UHD_4K.minimumFreeBytes)   // as before settings existed
        assertTrue(CaptureResolution.FHD_1080.minimumFreeBytes < CaptureResolution.UHD_4K.minimumFreeBytes)
        // A recording's size back to its setting; a replayed file of another size takes the nearest.
        assertEquals(CaptureResolution.UHD_4K, CaptureResolution.forSource(3840, 2160))
        assertEquals(CaptureResolution.FHD_1080, CaptureResolution.forSource(1920, 1080))
        assertEquals(CaptureResolution.FHD_1080, CaptureResolution.forSource(2704, 1520))
        // The saved size if the camera can, else the other, else nothing.
        val both = CaptureResolution.entries.toSet()
        assertEquals(CaptureResolution.FHD_1080, CaptureResolution.pick(CaptureResolution.FHD_1080, both))
        assertEquals(CaptureResolution.FHD_1080, CaptureResolution.pick(CaptureResolution.UHD_4K, setOf(CaptureResolution.FHD_1080)))
        assertEquals(CaptureResolution.UHD_4K, CaptureResolution.pick(CaptureResolution.FHD_1080, setOf(CaptureResolution.UHD_4K)))
        assertNull(CaptureResolution.pick(CaptureResolution.UHD_4K, emptySet()))
    }

    @Test
    fun settingsDefaultToCourtBeforeAt4K() {
        // Nothing saved, or a value no build writes: the defaults.
        assertEquals(CourtTiming.BEFORE, CourtTiming.from(null))
        assertEquals(CourtTiming.BEFORE, CourtTiming.from("sometime"))
        assertEquals(CaptureResolution.UHD_4K, CaptureResolution.from(null))
        assertEquals(CaptureResolution.UHD_4K, CaptureResolution.from("hd720"))
        // The stored keys are iOS's.
        assertEquals(listOf("before", "after"), CourtTiming.entries.map { it.key })
        assertEquals(listOf("uhd4k", "fhd1080"), CaptureResolution.entries.map { it.key })
        for (timing in CourtTiming.entries) assertEquals(timing, CourtTiming.from(timing.key))
        for (size in CaptureResolution.entries) assertEquals(size, CaptureResolution.from(size.key))
    }

    @Test
    fun courtAtCreationManifestRoundTrips() {
        // Court tapped before recording, at 1080p: live, with far proxies.
        val m = manifest().copy(state = MatchManifest.State.calibrated, sourceWidth = 1920, sourceHeight = 1080,
            band = MatchManifest.Band(500, 50, 1400, 300), liveCourt = true)
        val json = Json { encodeDefaults = true }
        val back = Json { ignoreUnknownKeys = true }.decodeFromString(MatchManifest.serializer(),
            json.encodeToString(MatchManifest.serializer(), m)).validated(id)
        assertEquals(m, back)
        assertTrue(back.isLiveCourt)
        assertEquals(MatchManifest.farFile(1), back.segments.single().farFile)
        // A manifest from an older build has no liveCourt: the court-after-Stop path.
        val old = Json { ignoreUnknownKeys = true }.decodeFromString(MatchManifest.serializer(),
            json.encodeToString(MatchManifest.serializer(), manifest()).replace(""","liveCourt":null""", ""))
        assertNull(old.liveCourt)
        assertFalse(old.isLiveCourt)
        // No court, no live analysis, whatever the flag says.
        assertFalse(m.copy(courtCorners = null, band = null).isLiveCourt)
    }

    @Test
    fun farBandMinimumIsTheSameCourtAtBothSizes() {
        assertEquals(32, MatchManifest.minimumBand(3840))
        assertEquals(16, MatchManifest.minimumBand(1920))
        assertEquals(32, MatchManifest.minimumBand(2160, 540))
        assertEquals(16, MatchManifest.minimumBand(1080, 540))
        // A court tapped far away, then smaller still: 4K and 1080p agree on each.
        for (scale in listOf(1.0, 0.25, 0.08, 0.03)) {
            val cx = 480.0; val cy = 270.0
            val corners = listOf(Point2(100.0, 400.0), Point2(860.0, 400.0), Point2(600.0, 120.0), Point2(360.0, 120.0))
                .map { Point2(cx + (it.x - cx) * scale, cy + (it.y - cy) * scale) }
            val court = Homography.fromCourtCorners(corners)
            val at4k = FarBand.from(court, 3840, 2160)
            val at1080 = FarBand.from(court, 1920, 1080)
            assertEquals(MatchController.bandTooSmall(at4k), MatchController.bandTooSmall(at1080), "scale $scale")
        }
        // A band 20 px high is fine at 1080p (10 analysis px) though it would not be at 4K.
        val small = manifest().copy(sourceWidth = 1920, sourceHeight = 1080, band = MatchManifest.Band(900, 500, 940, 520))
        assertEquals(small, small.validated(id))
        assertThrows(MatchManifest.Invalid::class.java) { small.copy(sourceWidth = 3840, sourceHeight = 2160).validated(id) }
    }
}
