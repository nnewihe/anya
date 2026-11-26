package com.build2launch.anya2.engine

import java.io.File
import kotlin.math.abs
import kotlin.test.assertEquals
import org.junit.jupiter.api.Assumptions.assumeTrue

/** Element-wise equality with NaN == NaN; reports the first few mismatches. */
fun assertSame(got: DoubleArray, want: DoubleArray, label: String, tolerance: Double = 0.0) {
    assertEquals(want.size, got.size, "$label: length")
    val mismatches = ArrayList<String>()
    var count = 0
    for (i in 0 until minOf(got.size, want.size)) {
        val g = got[i]; val w = want[i]
        val same = (g.isNaN() && w.isNaN()) || g == w || abs(g - w) <= tolerance * (1 + abs(w))
        if (!same) {
            count += 1
            if (mismatches.size < 6) mismatches.add("[$i] got $g want $w")
        }
    }
    assertEquals(0, count, "$label: $count mismatches\n" + mismatches.joinToString("\n"))
}

fun assertSame(got: FloatArray, want: FloatArray, label: String, tolerance: Double = 0.0) =
    assertSame(DoubleArray(got.size) { got[it].toDouble() }, DoubleArray(want.size) { want[it].toDouble() }, label, tolerance)

/** Every exported corpus clip, or a skip when ANYA2_REPLAY is not set. */
fun corpusClips(): List<ReplayClip> {
    val root = System.getenv("ANYA2_REPLAY").orEmpty()
    assumeTrue(root.isNotEmpty(), "set ANYA2_REPLAY to an export_replay.py output directory")
    // ANYA2_CLIPS="22 25" limits the run to those clips while debugging.
    val only = System.getenv("ANYA2_CLIPS").orEmpty().split(" ").filter { it.isNotEmpty() }.toSet()
    val clips = ReplayClip.corpus(File(root), only)
    assumeTrue(clips.isNotEmpty(), "no clips under $root")
    return clips
}
