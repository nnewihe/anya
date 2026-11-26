// PerceptionLog.kt  --  port of Anya2Perception/PerceptionLog.swift, byte-compatible
//
// The durable record of analysis: one entry per pose sample, appended as it
// is analysed. After a kill, replaying the log rebuilds the live analysis in
// seconds instead of re-running pose on everything recorded so far. The file
// format is the iOS app's, so a log from either platform replays on the other.
//
// Entry layout (little-endian):
//   int32   source frame
//   uint8   camera: 0 = not a camera sample, 1 = registration failed, 2 = warp follows
//   9 x f64 the warp (only when camera == 2)
//   uint8   near people, uint8 far people
//   per person: 4 x f32 box, f32 confidence, 51 x f32 keypoints
// A kill mid-append leaves a torn last entry; reading stops before it, and
// the next append starts by cutting the file back to the last whole entry.
package com.build2launch.anya2.perception

import com.build2launch.anya2.engine.Homography
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** What a pose sample recorded about the camera. */
sealed class CameraSample {
    /** Not a camera sample. */
    data object None : CameraSample()
    /** A camera sample whose registration failed. */
    data object Failed : CameraSample()
    /** A camera sample and its registered warp. */
    class Registered(val warp: Homography) : CameraSample()
}

class LoggedSample(val sourceFrame: Int, val camera: CameraSample, val perceived: PerceivedSample)

class PerceptionLog(val file: File) {
    private var output: FileOutputStream? = null
    private var knownValidBytes: Long? = null   // from the last read, so append need not re-read

    /** Every whole entry in the file. */
    fun readAll(): List<LoggedSample> {
        val samples = ArrayList<LoggedSample>()
        readEach { samples.add(it) }
        return samples
    }

    /** Visit every whole entry in order. Returns the byte length they cover. */
    fun readEach(body: (LoggedSample) -> Unit): Long {
        if (!file.exists()) { knownValidBytes = 0; return 0 }
        val bytes = ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        var offset = 0
        while (true) {
            val (sample, length) = decode(bytes, offset) ?: break
            body(sample)
            offset += length
        }
        knownValidBytes = offset.toLong()
        return offset.toLong()
    }

    /** Append entries; `sync` also forces them to disk (once per segment, not per sample). */
    fun append(samples: List<LoggedSample>, sync: Boolean = true) {
        val stream = output ?: run {
            val valid = knownValidBytes ?: readEach { }
            java.io.RandomAccessFile(file, "rw").use { it.setLength(valid) }   // drop a torn tail
            FileOutputStream(file, true).also { output = it }
        }
        val data = ByteArrayOutputStream()
        for (sample in samples) encode(sample, data)
        stream.write(data.toByteArray())
        if (sync) stream.fd.sync()
    }

    fun close() { output?.close(); output = null }

    companion object {
        fun encode(sample: LoggedSample, out: ByteArrayOutputStream) {
            val nearPeople = sample.perceived.near.people
            val farPeople = sample.perceived.far.people
            val size = 4 + 1 + (if (sample.camera is CameraSample.Registered) 72 else 0) + 2 + (nearPeople + farPeople) * 56 * 4
            val b = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN)
            b.putInt(sample.sourceFrame)
            when (val camera = sample.camera) {
                CameraSample.None -> b.put(0)
                CameraSample.Failed -> b.put(1)
                is CameraSample.Registered -> { b.put(2); for (v in camera.warp.m) b.putDouble(v) }
            }
            b.put(nearPeople.toByte()); b.put(farPeople.toByte())
            for ((row, people) in listOf(sample.perceived.near to nearPeople, sample.perceived.far to farPeople)) {
                for (person in 0 until people) {
                    for (i in 0 until 4) b.putFloat(row.boxes[person * 4 + i])
                    b.putFloat(row.confidences[person])
                    for (i in 0 until 51) b.putFloat(row.keypoints[person * 51 + i])
                }
            }
            out.write(b.array())
        }

        fun decode(data: ByteBuffer, start: Int): Pair<LoggedSample, Int>? {
            var offset = start
            fun has(n: Int) = offset + n <= data.limit()
            if (!has(5)) return null
            val frame = data.getInt(offset); offset += 4
            val camera: CameraSample = when (data.get(offset).toInt()) {
                0 -> { offset += 1; CameraSample.None }
                1 -> { offset += 1; CameraSample.Failed }
                2 -> {
                    offset += 1
                    if (!has(72)) return null
                    val m = DoubleArray(9) { data.getDouble(offset + it * 8) }
                    offset += 72
                    CameraSample.Registered(Homography(m))
                }
                else -> return null
            }
            if (!has(2)) return null
            val nearCount = data.get(offset).toInt() and 0xFF
            val farCount = data.get(offset + 1).toInt() and 0xFF
            offset += 2
            if (nearCount > PerceiveRules.MAX_PERSONS || farCount > PerceiveRules.MAX_PERSONS) return null
            if (!has((nearCount + farCount) * 56 * 4)) return null
            val rows = listOf(PassRow(), PassRow())
            for ((pass, count) in listOf(nearCount, farCount).withIndex()) {
                for (person in 0 until count) {
                    for (i in 0 until 4) { rows[pass].boxes[person * 4 + i] = data.getFloat(offset); offset += 4 }
                    rows[pass].confidences[person] = data.getFloat(offset); offset += 4
                    for (i in 0 until 51) { rows[pass].keypoints[person * 51 + i] = data.getFloat(offset); offset += 4 }
                }
            }
            return Pair(LoggedSample(frame, camera, PerceivedSample(rows[0], rows[1])), offset - start)
        }
    }
}
