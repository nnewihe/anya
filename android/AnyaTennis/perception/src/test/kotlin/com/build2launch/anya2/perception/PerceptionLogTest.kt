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
}
