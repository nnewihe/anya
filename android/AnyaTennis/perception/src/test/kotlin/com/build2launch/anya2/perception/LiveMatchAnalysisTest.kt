// The camera bookkeeping and the queue between the two clocks, on the corpus
// replay clips: committed warps never change, and finish() equals runBatch on
// the same detections with the same (finished) camera track.
package com.build2launch.anya2.perception

import com.build2launch.anya2.engine.*
import java.io.File
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import org.junit.jupiter.api.Assumptions.assumeTrue

/** A deterministic least-squares homography (DLT normal equations): only its determinism matters here. */
internal fun testFitter(source: DoubleArray, target: DoubleArray): Homography? {
    val n = source.size / 2
    val ata = Array(8) { DoubleArray(8) }
    val atb = DoubleArray(8)
    for (i in 0 until n) {
        val x = source[i * 2]; val y = source[i * 2 + 1]; val u = target[i * 2]; val v = target[i * 2 + 1]
        for ((row, rhs) in listOf(doubleArrayOf(x, y, 1.0, 0.0, 0.0, 0.0, -x * u, -y * u) to u,
                                  doubleArrayOf(0.0, 0.0, 0.0, x, y, 1.0, -x * v, -y * v) to v)) {
            for (a in 0 until 8) { atb[a] += row[a] * rhs; for (b in 0 until 8) ata[a][b] += row[a] * row[b] }
        }
    }
    for (i in 0 until 8) {
        var p = i
        for (j in i + 1 until 8) if (abs(ata[j][i]) > abs(ata[p][i])) p = j
        val t = ata[i]; ata[i] = ata[p]; ata[p] = t
        val tb = atb[i]; atb[i] = atb[p]; atb[p] = tb
        if (abs(ata[i][i]) < 1e-12) return null
        for (j in i + 1 until 8) {
            val f = ata[j][i] / ata[i][i]
            for (k in i until 8) ata[j][k] -= f * ata[i][k]
            atb[j] -= f * atb[i]
        }
    }
    val h = DoubleArray(8)
    for (i in 7 downTo 0) {
        var s = atb[i]
        for (k in i + 1 until 8) s -= ata[i][k] * h[k]
        h[i] = s / ata[i][i]
    }
    return Homography(h + doubleArrayOf(1.0))
}

class LiveMatchAnalysisTest {
    private fun clips(): List<ReplayClip> {
        val root = System.getenv("ANYA2_REPLAY").orEmpty()
        assumeTrue(root.isNotEmpty(), "set ANYA2_REPLAY to an export_replay.py output directory")
        val only = System.getenv("ANYA2_CLIPS").orEmpty().split(" ").filter { it.isNotEmpty() }.toSet()
        return ReplayClip.corpus(File(root), only).also { assumeTrue(it.isNotEmpty()) }
    }

    private fun rowOf(pass: PoseDetections, sample: Int): PassRow {
        require(pass.people == PerceiveRules.MAX_PERSONS)
        return PassRow(pass.keypoints.copyOfRange(sample * 8 * 51, (sample + 1) * 8 * 51),
            pass.boxes.copyOfRange(sample * 8 * 4, (sample + 1) * 8 * 4),
            pass.confidences.copyOfRange(sample * 8, (sample + 1) * 8))
    }

    @Test fun liveMatchEqualsBatchWithTheFinishedCameraTrack() {
        val model = WalkingModel.bundled()
        for (clip in clips()) {
            val name = clip.meta.clip
            val near = clip.poseDetections("near")
            val far = clip.poseDetections("far")
            val sourceFPS = clip.meta.fps * clip.meta.stride
            val python = clip.geometry
            val corners = clip.meta.corners.map { Point2(it[0], it[1]) }
            val step = CameraRules.sampleStep(sourceFPS)
            val camera = LiveCameraTrack(null, corners, step, ::testFitter)
            val live = LiveMatchAnalysis(camera, python.referenceHomography, sourceFPS, model)
            assertEquals(clip.meta.stride, live.poseStride, "$name pose stride")
            val random = java.util.Random(name.hashCode().toLong())
            val total = minOf(near.samples, far.samples)
            var midCommitted: List<Homography> = emptyList()
            for (i in 0 until total) {
                val frame = i * live.poseStride
                // Python's own warp at this frame stands in for a registration; 10% fail.
                val logged = if (!camera.isSampleFrame(frame)) CameraSample.None
                    else if (random.nextDouble() < 0.1) CameraSample.Failed
                    else CameraSample.Registered(python.cameraTrack.warps[python.cameraTrack.sampleIndex(frame)])
                live.replay(PerceivedSample(rowOf(near, i), rowOf(far, i)), frame, logged)
                if (i == total / 2) midCommitted = camera.committed.toList()
            }
            val result = live.finish()
            val track = camera.finish()
            for ((k, warp) in midCommitted.withIndex()) {
                assertContentEquals(warp.m, track.warps[k].m, "$name: committed camera warp $k changed")
            }
            val batch = runBatch(near, far, Geometry(python.referenceHomography, track), model)
            assertSame(batch.live, result.live, "$name live score")
            assertEquals(batch.nearServes, result.nearServes, "$name near serves")
            assertEquals(batch.farServes, result.farServes, "$name far serves")
            assertEquals(batch.pointEnds, result.pointEnds, "$name point ends")
            assertEquals(batch.reel.segments.map { listOf(it.start, it.stop, it.side) },
                result.reel.segments.map { listOf(it.start, it.stop, it.side) }, "$name segments")
        }
    }

    /**
     * The court tapped after Stop: near people logged while recording, far people
     * + camera logged by the finisher in random chunks -- torn once by a kill and
     * resumed by a fresh log -- then replayed through DeferredLog. Must give
     * exactly the joined run's result.
     */
    @Test fun deferredFarEqualsJoined() {
        val model = WalkingModel.bundled()
        val folder = kotlin.io.path.createTempDirectory("deferred").toFile()
        try {
            for (clip in clips()) {
                val name = clip.meta.clip
                val near = clip.poseDetections("near")
                val far = clip.poseDetections("far")
                val sourceFPS = clip.meta.fps * clip.meta.stride
                val python = clip.geometry
                val corners = clip.meta.corners.map { Point2(it[0], it[1]) }
                val step = CameraRules.sampleStep(sourceFPS)
                fun analysis() = LiveMatchAnalysis(LiveCameraTrack(null, corners, step, ::testFitter),
                    python.referenceHomography, sourceFPS, model)
                val joined = analysis()
                val total = minOf(near.samples, far.samples)
                val random = java.util.Random(name.hashCode().toLong() + 11)
                val cameras = (0 until total).map { i ->
                    val frame = i * joined.poseStride
                    if (!joined.camera.isSampleFrame(frame)) CameraSample.None
                    else if (random.nextDouble() < 0.1) CameraSample.Failed
                    else CameraSample.Registered(python.cameraTrack.warps[python.cameraTrack.sampleIndex(frame)])
                }
                for (i in 0 until total) {
                    joined.replay(PerceivedSample(rowOf(near, i), rowOf(far, i)), i * joined.poseStride, cameras[i])
                }
                val expected = joined.finish()

                // While recording: near only.
                val nearLog = PerceptionLog(File(folder, "$name-near.log"))
                nearLog.append((0 until total).map {
                    LoggedSample(it * joined.poseStride, CameraSample.None, PerceivedSample(rowOf(near, it), PassRow()))
                })
                nearLog.close()
                // After the taps: far + camera, in random chunks, torn once by a kill.
                val finishFile = File(folder, "$name-finish.log")
                var finishLog = PerceptionLog(finishFile)
                fun entry(i: Int) = LoggedSample(i * joined.poseStride, cameras[i], PerceivedSample(PassRow(), rowOf(far, i)))
                val killAt = total / 2 + random.nextInt(maxOf(1, total / 4))
                var i = 0
                while (i < total) {
                    val chunk = minOf(total - i, 1 + random.nextInt(40))
                    if (killAt in i until i + chunk) {
                        finishLog.close()
                        val bytes = java.io.ByteArrayOutputStream().also { PerceptionLog.encode(entry(i), it) }.toByteArray()
                        java.io.FileOutputStream(finishFile, true).use { it.write(bytes, 0, bytes.size / 2) }   // torn tail
                        finishLog = PerceptionLog(finishFile)                                                  // the app restarts
                    }
                    finishLog.append((i until i + chunk).map(::entry), sync = false)
                    i += chunk
                }
                finishLog.close()
                val deferred = analysis()
                var merged = 0
                DeferredLog.readEach(nearLog, PerceptionLog(finishFile)) {
                    deferred.replay(it.perceived, it.sourceFrame, it.camera)
                    merged += 1
                }
                assertEquals(total, merged, "$name merged entries")
                val result = deferred.finish()
                assertSame(expected.live, result.live, "$name live score")
                assertEquals(expected.nearServes, result.nearServes, "$name near serves")
                assertEquals(expected.farServes, result.farServes, "$name far serves")
                assertEquals(expected.pointEnds, result.pointEnds, "$name point ends")
                assertEquals(expected.reel.segments.map { listOf(it.start, it.stop, it.side) },
                    result.reel.segments.map { listOf(it.start, it.stop, it.side) }, "$name segments")
            }
        } finally {
            folder.deleteRecursively()
        }
    }

    private fun assertSame(want: DoubleArray, got: DoubleArray, label: String) {
        assertEquals(want.size, got.size, "$label length")
        val diffs = want.indices.count { !(want[it] == got[it] || (want[it].isNaN() && got[it].isNaN())) }
        assertEquals(0, diffs, "$label: $diffs differ")
    }
}
