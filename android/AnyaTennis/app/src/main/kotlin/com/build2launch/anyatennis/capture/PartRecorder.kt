// PartRecorder.kt -- one part of a match being recorded: what MatchController's
// video handler does on iOS, on the frame thread. Every frame goes to the
// master; pose-sample frames to the proxies. A watchdog ends the part (with a
// message) if a writer fails or the disk is nearly full, instead of recording
// nothing while the clock runs.
package com.build2launch.anyatennis.capture

import com.build2launch.anyatennis.storage.MatchStore
import java.util.concurrent.atomic.AtomicInteger

class PartRecorder(
    val master: MasterRecorder,
    val proxies: ProxyRecorder,
    private val firstFrame: Int,
    private val onProblem: (String) -> Unit,
) : FrameSink {
    private val lastFrame = AtomicInteger(-1)   // frames into the part, read by the main thread
    private var reported = false

    /** Frames written so far in this part. */
    val frameCount: Int get() = lastFrame.get() + 1

    override fun attach(gl: GlCore) {
        master.attach(gl)
        proxies.attach(gl)
    }

    override fun frame(gl: GlCore, draw: FrameDrawer, timestampNanos: Long) {
        val frame = proxies.sourceFrame(timestampNanos)
        master.frame(gl, draw, timestampNanos)
        proxies.frame(gl, draw, frame)
        lastFrame.set(frame - firstFrame)
        if (reported || frame % 30 != 0) return
        val problem = when {
            !master.isHealthy -> master.error?.message ?: "the video writer failed"
            !proxies.isHealthy -> proxies.error?.message ?: "the analysis writer failed"
            MatchStore.freeBytes() < 1_500_000_000L -> "the phone is out of storage"
            else -> null
        }
        if (problem != null) { reported = true; onProblem(problem) }
    }

    override fun detach(gl: GlCore) {
        master.detach(gl)
        proxies.detach(gl)
    }

    /** After the pipeline has let go of this sink: close both writers. */
    fun finish() {
        master.finish()
        proxies.finish()
    }
}
