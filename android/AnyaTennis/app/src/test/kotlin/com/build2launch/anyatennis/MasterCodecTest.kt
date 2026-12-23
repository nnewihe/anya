// MasterCodec.pick: the master's encoder from what the phone offers.
package com.build2launch.anyatennis

import com.build2launch.anyatennis.capture.MasterCodec
import com.build2launch.anyatennis.capture.MasterCodec.Candidate
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Test

class MasterCodecTest {
    private val hevc = "video/hevc"
    private val avc = "video/avc"

    @Test fun `hardware HEVC when the phone has it`() {
        val choice = MasterCodec.pick(listOf(
            Candidate("c2.hw.avc", avc, hardware = true, fits = true, avcHigh = true),
            Candidate("c2.hw.hevc", hevc, hardware = true, fits = true)), 25_000_000)
        assertEquals(MasterCodec.Choice("c2.hw.hevc", hevc, 25_000_000), choice)
    }

    @Test fun `no HEVC encoder at all falls back to H264 at one and a half times the rate`() {
        val choice = MasterCodec.pick(listOf(Candidate("c2.hw.avc", avc, hardware = true, fits = true, avcHigh = true)), 25_000_000)
        assertEquals(MasterCodec.Choice("c2.hw.avc", avc, 37_500_000, avcHighProfile = true), choice)
    }

    @Test fun `an HEVC encoder that cannot do the size is passed over`() {
        val choice = MasterCodec.pick(listOf(
            Candidate("c2.hw.hevc", hevc, hardware = true, fits = false),
            Candidate("c2.hw.avc", avc, hardware = true, fits = true)), 10_000_000)
        assertEquals("c2.hw.avc", choice?.name)
        assertEquals(false, choice?.avcHighProfile)
    }

    @Test fun `hardware H264 beats software HEVC`() {
        val choice = MasterCodec.pick(listOf(
            Candidate("c2.android.hevc.encoder", hevc, hardware = false, fits = true),
            Candidate("c2.hw.avc", avc, hardware = true, fits = true)), 10_000_000)
        assertEquals("c2.hw.avc", choice?.name)
    }

    @Test fun `software only still records`() {
        val choice = MasterCodec.pick(listOf(Candidate("c2.android.avc.encoder", avc, hardware = false, fits = true)), 10_000_000)
        assertEquals("c2.android.avc.encoder", choice?.name)
    }

    @Test fun `an encoder that claims the size but not the rate is tried, after any that claim both`() {
        val sizeOnlyHevc = Candidate("c2.hw.hevc", hevc, hardware = true, fits = false, fitsSize = true)
        assertEquals("c2.hw.hevc", MasterCodec.pick(listOf(sizeOnlyHevc), 10_000_000)?.name)
        val avcBoth = Candidate("c2.android.avc.encoder", avc, hardware = false, fits = true)
        assertEquals("c2.android.avc.encoder", MasterCodec.pick(listOf(sizeOnlyHevc, avcBoth), 10_000_000)?.name)
    }

    @Test fun `nothing that fits gives null`() {
        assertNull(MasterCodec.pick(listOf(Candidate("c2.hw.hevc", hevc, hardware = true, fits = false)), 25_000_000))
        assertNull(MasterCodec.pick(emptyList(), 25_000_000))
    }
}
