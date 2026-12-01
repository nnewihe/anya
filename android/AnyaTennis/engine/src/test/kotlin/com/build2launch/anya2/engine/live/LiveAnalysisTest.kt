// The live pipeline must be the batch pipeline, delivered early (port of
// ios/AnyaTennis LiveAnalysisTests).
//
// For every corpus clip the pose samples are fed in random-sized chunks (the
// same SplitMix64 seeding as iOS, so a failure reproduces), and:
//   - everything committed part-way through must be unchanged at the end;
//   - finish() must equal runBatch on the same detections, exactly.
package com.build2launch.anya2.engine.live

import com.build2launch.anya2.engine.*
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class LiveAnalysisTest {
    /** SplitMix64. */
    private class SeededGenerator(var state: Long) {
        fun next(): Long {
            state += -0x61c8864680b583ebL   // 0x9E3779B97F4A7C15
            var z = state
            z = (z xor (z ushr 30)) * -0x40a7b892e31b1a47L   // 0xBF58476D1CE4E5B9
            z = (z xor (z ushr 27)) * -0x6b2fb644ecceee15L   // 0x94D049BB133111EB
            return z xor (z ushr 31)
        }
        fun nextInt(from: Int, toInclusive: Int): Int =
            from + java.lang.Long.remainderUnsigned(next(), (toInclusive - from + 1).toLong()).toInt()
    }

    @Test fun liveEqualsBatchUnderRandomChunking() {
        val model = WalkingModel.bundled()
        for (clip in corpusClips()) {
            val name = clip.meta.clip
            val near = clip.poseDetections("near")
            val far = clip.poseDetections("far")
            val batch = runBatch(near, far, clip.geometry, model)

            val live = LiveAnalysis(near.fps, near.stride, clip.geometry, model)
            val generator = SeededGenerator(name.toLongOrNull() ?: 0L)
            val total = minOf(near.samples, far.samples)
            var next = 0
            var midWalking: List<DoubleArray>? = null
            var midLive: List<DoubleArray> = emptyList()
            var midTrophy = DoubleArray(0)
            while (next < total) {
                val chunk = generator.nextInt(1, 300)
                val samples = (next until minOf(total, next + chunk)).map { PooledSample.of(near, far, it) }
                live.append(samples)
                next += samples.size
                if (midWalking == null && next >= total / 2) {
                    midWalking = (0 until 2).map { live.committedWalkingProbability(it) }
                    midLive = (0 until 2).map { live.committedSmoothedLive(it) }
                    midTrophy = live.committedNearTrophy(0)
                    assertTrue(live.samplesFinal > 0, "$name: nothing final mid-match")
                    assertTrue(next - live.samplesFinal <= LiveLookahead.FEATURES + LiveLookahead.LIVE_SMOOTHING,
                        "$name: live score lagging more than the lookahead")
                }
            }
            val result = live.finish()

            // Committed values never changed.
            for (lead in 0 until 2) {
                assertContentEquals(midWalking!![lead], live.committedWalkingProbability(lead).copyOf(midWalking[lead].size),
                    "$name: committed walking probability changed")
                assertContentEquals(midLive[lead], live.committedSmoothedLive(lead).copyOf(midLive[lead].size),
                    "$name: committed live score changed")
            }
            val trophy = live.committedNearTrophy(0)
            assertTrue(midTrophy.indices.all { trophy[it] == midTrophy[it] || (trophy[it].isNaN() && midTrophy[it].isNaN()) },
                "$name: committed trophy score changed")

            // ...and the whole result is the batch result, exactly.
            assertSame(result.endSignals.walkingProbability, batch.endSignals.walkingProbability, "$name walking")
            for (signal in NearEndRules.SIGNAL_NAMES) {
                assertSame(result.endSignals.nearEnd.getValue(signal), batch.endSignals.nearEnd.getValue(signal), "$name $signal")
            }
            assertSame(result.live, batch.live, "$name live score")
            assertEquals(batch.nearServes, result.nearServes, "$name near serves")
            assertEquals(batch.farServes, result.farServes, "$name far serves")
            assertEquals(batch.pointEnds, result.pointEnds, "$name point ends")
            assertEquals(batch.reel.segments.size, result.reel.segments.size, "$name segment count")
            for ((a, b) in result.reel.segments.zip(batch.reel.segments)) {
                assertEquals(listOf(b.start, b.stop, b.serveT, b.endT), listOf(a.start, a.stop, a.serveT, a.endT), "$name segment")
                assertEquals(b.side, a.side); assertEquals(b.endSource, a.endSource); assertEquals(b.notes, a.notes)
            }
        }
    }
}
