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
//
// Losing power (or the emulator restarting) can leave worse: the file's length
// reached the disk but its last blocks did not, so it ends in zeros. Seven zero
// bytes are a valid-looking entry (frame 0, nobody seen), so whole entries are
// also checked against the log's invariant, one entry per pose sample, in
// order, evenly spaced: reading stops at the first entry that breaks it, and
// the next append cuts the file back there. What is lost is re-analysed.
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

    /** Visit every whole, consistent entry in order. Returns the byte length they cover. */
    fun readEach(body: (LoggedSample) -> Unit): Long {
        if (!file.exists()) { knownValidBytes = 0; return 0 }
        val entries = Entries(ByteBuffer.wrap(file.readBytes()).order(ByteOrder.LITTLE_ENDIAN))
        while (entries.hasNext()) body(entries.next())
        knownValidBytes = entries.validBytes.toLong()
        return entries.validBytes.toLong()
    }

    /** The whole, consistent entries in order, one at a time (for walking two logs together). */
    fun reader(): Iterator<LoggedSample> =
        Entries(ByteBuffer.wrap(if (file.exists()) file.readBytes() else ByteArray(0)).order(ByteOrder.LITTLE_ENDIAN))

    /** Decodes entries front to back, ending at a torn entry or the first that breaks the log's order. */
    private class Entries(private val bytes: ByteBuffer) : Iterator<LoggedSample> {
        var validBytes = 0
            private set
        private var previous: Int? = null
        private var step: Int? = null
        private var next = advance()

        private fun advance(): Pair<LoggedSample, Int>? {
            val decoded = decode(bytes, validBytes) ?: return null
            val frame = decoded.first.sourceFrame
            val last = previous
            if (last != null) {
                if (frame <= last) return null
                val known = step
                if (known != null && frame - last != known) return null
                step = frame - last
            } else if (frame < 0) {
                return null
            }
            return decoded
        }

        override fun hasNext() = next != null
        override fun next(): LoggedSample {
            val (sample, length) = next ?: throw NoSuchElementException()
            validBytes += length
            previous = sample.sourceFrame
            next = advance()
            return sample
        }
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

/**
 * A court tapped after Stop (DeferredLog in PerceptionLog.swift). While
 * recording, only the near pass runs: `near` has one entry per pose sample with
 * near people only. After the taps, the finisher writes `finish`: the same
 * samples in order with far people and the camera registration (near empty).
 * Together they are what a live run with the court known from the start would
 * have logged.
 */
object DeferredLog {
    /**
     * Every sample `finish` covers, merged with its near entry, in order. Stops at
     * the first `finish` entry with no near entry (a damaged log is not trusted past it).
     */
    fun readEach(near: PerceptionLog, finish: PerceptionLog, body: (LoggedSample) -> Unit) {
        val nearEntries = near.reader()
        val finishEntries = finish.reader()
        var nearEntry = if (nearEntries.hasNext()) nearEntries.next() else null
        while (finishEntries.hasNext()) {
            val f = finishEntries.next()
            while (nearEntry != null && nearEntry.sourceFrame < f.sourceFrame) {
                nearEntry = if (nearEntries.hasNext()) nearEntries.next() else null
            }
            val n = nearEntry ?: return
            if (n.sourceFrame != f.sourceFrame) return
            body(LoggedSample(f.sourceFrame, f.camera, PerceivedSample(n.perceived.near, f.perceived.far)))
            nearEntry = if (nearEntries.hasNext()) nearEntries.next() else null
        }
    }
}
