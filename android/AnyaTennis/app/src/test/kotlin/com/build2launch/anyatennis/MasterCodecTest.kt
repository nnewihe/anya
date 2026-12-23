// MasterCodec.rank: the order the master's encoders are tried in. Nothing is
// dropped for what it claims; MasterRecorder keeps the first that starts.
package com.build2launch.anyatennis

import com.build2launch.anyatennis.capture.MasterCodec
import com.build2launch.anyatennis.capture.MasterCodec.Candidate
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class MasterCodecTest {
    private val hevc = "video/hevc"
    private val avc = "video/avc"
    private fun names(offered: List<Candidate>) = MasterCodec.rank(offered, 10_000_000).map { it.name }

    @Test fun `hardware HEVC first, then hardware H264, then software`() {
        assertEquals(listOf("hw.hevc", "hw.avc", "sw.hevc", "sw.avc"), names(listOf(
            Candidate("sw.avc", avc, hardware = false, fits = true),
            Candidate("hw.avc", avc, hardware = true, fits = true),
            Candidate("sw.hevc", hevc, hardware = false, fits = true),
            Candidate("hw.hevc", hevc, hardware = true, fits = true))))
    }

    @Test fun `H264 gets one and a half times the rate and High where offered`() {
        val ranked = MasterCodec.rank(listOf(
            Candidate("hw.avc", avc, hardware = true, fits = true, avcHigh = true),
            Candidate("hw.hevc", hevc, hardware = true, fits = true)), 25_000_000)
        assertEquals(listOf(MasterCodec.Choice("hw.hevc", hevc, 25_000_000),
            MasterCodec.Choice("hw.avc", avc, 37_500_000, avcHighProfile = true)), ranked)
    }

    @Test fun `claims order the list - size and rate, then size, then neither`() {
        assertEquals(listOf("sw.avc", "hw.hevc", "hw.avc"), names(listOf(
            Candidate("hw.avc", avc, hardware = true, fits = false, fitsSize = false),
            Candidate("hw.hevc", hevc, hardware = true, fits = false, fitsSize = true),
            Candidate("sw.avc", avc, hardware = false, fits = true))))
    }

    @Test fun `an encoder that claims nothing is still tried (the TCL that denied 1080p)`() {
        assertEquals(listOf("c2.mtk.avc.encoder", "c2.android.avc.encoder"), names(listOf(
            Candidate("c2.android.avc.encoder", avc, hardware = false, fits = false),
            Candidate("c2.mtk.avc.encoder", avc, hardware = true, fits = false))))
    }
}
