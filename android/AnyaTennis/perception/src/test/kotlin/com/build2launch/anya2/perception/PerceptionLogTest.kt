package com.build2launch.anya2.perception

import com.build2launch.anya2.engine.Homography
import java.io.File
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class PerceptionLogTest {
    private fun row(people: Int, seed: Int): PassRow {
        val r = PassRow()
        for (p in 0 until people) {
            for (i in 0 until 4) r.boxes[p * 4 + i] = (seed * 100 + p * 10 + i).toFloat()
            r.confidences[p] = 0.5f + p * 0.01f
            for (i in 0 until 51) r.keypoints[p * 51 + i] = (seed + p + i * 0.5).toFloat()
        }
        return r
    }

    private fun sample(frame: Int, camera: CameraSample) =
        LoggedSample(frame, camera, PerceivedSample(row(frame % 3, frame), row(frame % 2 + 1, frame + 7)))

    @Test fun roundTripsAndDropsATornTail() {
        val file = File.createTempFile("perception", ".log").also { it.delete(); it.deleteOnExit() }
        val warp = Homography(doubleArrayOf(1.0, 0.01, 2.0, -0.02, 1.0, 3.0, 1e-6, 0.0, 1.0))
        val samples = listOf(sample(0, CameraSample.Registered(warp)), sample(2, CameraSample.None),
            sample(4, CameraSample.None), sample(6, CameraSample.Failed))
        PerceptionLog(file).apply { append(samples); close() }
        // A kill mid-append: half of a fifth entry.
        val whole = file.length()
        file.appendBytes(ByteArray(37) { 1 })

        val log = PerceptionLog(file)
        val read = log.readAll()
        assertEquals(samples.size, read.size)
        for ((a, b) in samples.zip(read)) {
            assertEquals(a.sourceFrame, b.sourceFrame)
            assertEquals(a.camera::class, b.camera::class)
            if (a.camera is CameraSample.Registered) assertContentEquals((a.camera as CameraSample.Registered).warp.m, (b.camera as CameraSample.Registered).warp.m)
            for ((x, y) in listOf(a.perceived.near to b.perceived.near, a.perceived.far to b.perceived.far)) {
                assertContentEquals(x.boxes.map { it.toRawBits() }, y.boxes.map { it.toRawBits() })
                assertContentEquals(x.keypoints.map { it.toRawBits() }, y.keypoints.map { it.toRawBits() })
                assertContentEquals(x.confidences.map { it.toRawBits() }, y.confidences.map { it.toRawBits() })
            }
        }
        // The next append cuts the torn tail first.
        log.append(listOf(sample(8, CameraSample.None)))
        log.close()
        assertTrue(file.length() > whole)
        assertEquals(listOf(0, 2, 4, 6, 8), PerceptionLog(file).readAll().map { it.sourceFrame })
    }

    private fun tempLog() = File.createTempFile("perception", ".log").also { it.delete(); it.deleteOnExit() }

    /** What losing power mid-match leaves: the length on disk, the last blocks never written (zeros to a 4 KiB page). */
    private fun zeroTail(file: File) {
        val pad = 4096 - (file.length() % 4096).toInt() + 4096
        file.appendBytes(ByteArray(pad))
    }

    @Test fun stopsAtAZeroFilledTailAndCutsItOnTheNextAppend() {
        // Match e94a90a5 on the emulator: entries to frame 2168, then zeros that
        // decoded as "frame 0, nobody seen", and replay refused them.
        val file = tempLog()
        val stride = 4
        PerceptionLog(file).apply { append((0..10).map { sample(it * stride, CameraSample.None) }); close() }
        zeroTail(file)

        val log = PerceptionLog(file)
        assertEquals((0..10).map { it * stride }, log.readAll().map { it.sourceFrame })
        log.append(listOf(sample(44, CameraSample.Failed)))
        log.close()
        assertEquals((0..11).map { it * stride }, PerceptionLog(file).readAll().map { it.sourceFrame })
    }

    @Test fun stopsAtAGapOrAStepBackwards() {
        val gapped = tempLog()
        PerceptionLog(gapped).apply { append(listOf(0, 4, 8, 16, 20).map { sample(it, CameraSample.None) }); close() }
        assertEquals(listOf(0, 4, 8), PerceptionLog(gapped).readAll().map { it.sourceFrame })
        assertEquals(listOf(0, 4, 8), PerceptionLog(gapped).reader().asSequence().map { it.sourceFrame }.toList())

        val backwards = tempLog()
        PerceptionLog(backwards).apply { append(listOf(0, 4, 8, 4, 12).map { sample(it, CameraSample.None) }); close() }
        assertEquals(listOf(0, 4, 8), PerceptionLog(backwards).readAll().map { it.sourceFrame })
    }

    @Test fun deferredLogReplaysInOrderAfterBothLogsLostTheirTails() {
        // Court tapped before recording: both logs written as it goes, both cut short by a power loss.
        val near = tempLog()
        val finish = tempLog()
        PerceptionLog(near).apply { append((0..20).map { sample(it * 4, CameraSample.None) }); close() }
        PerceptionLog(finish).apply {
            append((0..17).map { LoggedSample(it * 4, if (it % 3 == 0) CameraSample.Failed else CameraSample.None,
                PerceivedSample(PassRow(), row(1, it))) })
            close()
        }
        zeroTail(near)
        zeroTail(finish)
        val frames = ArrayList<Int>()
        DeferredLog.readEach(PerceptionLog(near), PerceptionLog(finish)) { frames += it.sourceFrame }
        // What LiveMatchAnalysis.replay requires: in order, without gaps, from 0.
        assertEquals((0..17).map { it * 4 }, frames)
    }
}
