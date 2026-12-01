// LiveMatchAnalysis.kt  --  port of Anya2Perception/LiveMatchAnalysis.swift
//
// Everything that happens to one pose sample while recording, in order:
//   perception (Perceiver)  ->  camera track (LiveCameraTrack, every 3rd
//   sample)  ->  stages 5-8 (LiveAnalysis)
//
// A pose sample may enter the tracker only once the camera track covers its
// frame with a FINAL warp: the tracker projects each player with the warp
// NEAREST that frame, and until a later camera sample exists the nearest one
// is not yet known. So samples queue here for ~0.6 s first.
//
// At Stop, `finish()` completes the camera track, releases the queue and
// returns exactly what the batch pipeline gives for the same samples.
package com.build2launch.anya2.perception

import com.build2launch.anya2.engine.BatchResult
import com.build2launch.anya2.engine.CameraTrack
import com.build2launch.anya2.engine.Geometry
import com.build2launch.anya2.engine.Homography
import com.build2launch.anya2.engine.PooledSample
import com.build2launch.anya2.engine.ReelConfig
import com.build2launch.anya2.engine.WalkingModel
import com.build2launch.anya2.engine.live.LiveAnalysis

class LiveMatchAnalysis(
    val camera: LiveCameraTrack,
    referenceHomography: Homography,
    sourceFPS: Double,
    walkingModel: WalkingModel,
    reelConfig: ReelConfig = ReelConfig(),
) {
    val poseStride: Int
    val geometry = Geometry(referenceHomography)
    val analysis: LiveAnalysis
    private val waiting = ArrayDeque<Pair<Int, PooledSample>>()
    private var nextSourceFrame = 0
    private var warpsInGeometry = 0      // committed camera samples already handed to Geometry
    private var finished: BatchResult? = null

    init {
        val (stride, fps) = PerceiveRules.stride(sourceFPS)
        poseStride = stride
        analysis = LiveAnalysis(fps, stride, geometry, walkingModel, reelConfig)
    }

    /** The source frame the next pose sample must come from. */
    val expectedSourceFrame: Int get() = nextSourceFrame

    /**
     * Add the next pose sample. `cameraFrame`: its 960x540 greyscale frame,
     * needed when the frame is also a camera sample. Returns what the
     * perception log should record about the camera.
     */
    fun add(perceived: PerceivedSample, sourceFrame: Int, cameraFrame: GrayImage?): CameraSample {
        check(sourceFrame == nextSourceFrame) { "pose samples must arrive in order, without gaps" }
        nextSourceFrame += poseStride
        var logged: CameraSample = CameraSample.None
        if (camera.isSampleFrame(sourceFrame)) {
            if (cameraFrame != null) camera.add(cameraFrame, sourceFrame) else camera.add(null, sourceFrame)   // unreadable: a failed sample
            logged = camera.lastRegisteredWarp?.let { CameraSample.Registered(it) } ?: CameraSample.Failed
        }
        waiting.addLast(Pair(sourceFrame, perceived.pooled))
        release(finished = false)
        return logged
    }

    /** Replay one logged sample after a restart: the camera's registration result is replayed rather than recomputed. */
    fun replay(perceived: PerceivedSample, sourceFrame: Int, camera: CameraSample) {
        check(sourceFrame == nextSourceFrame) { "logged samples must replay in order, without gaps" }
        nextSourceFrame += poseStride
        when (camera) {
            CameraSample.None -> {}
            CameraSample.Failed -> this.camera.add(null, sourceFrame)
            is CameraSample.Registered -> this.camera.add(camera.warp, sourceFrame)
        }
        waiting.addLast(Pair(sourceFrame, perceived.pooled))
        release(finished = false)
    }

    /** The whole match. Safe to call again (a retried export): the first result is kept. */
    fun finish(): BatchResult {
        finished?.let { return it }
        geometry.replaceCameraTrack(camera.finish())
        release(finished = true)
        return analysis.finish().also { finished = it }
    }

    /** Hand the tracker every waiting sample the camera track now covers. */
    private fun release(finished: Boolean) {
        if (finished) {
            analysis.append(waiting.map { it.second })
            waiting.clear()
            return
        }
        val covered = camera.committedThroughFrame ?: return
        var readyCount = 0
        for (entry in waiting) { if (entry.first <= covered) readyCount += 1 else break }
        if (readyCount == 0) return
        // Hand Geometry only the newly final warps (copying the whole track
        // each time would be quadratic over a 2-hour match).
        val committed = camera.committed
        if (warpsInGeometry == 0) {
            geometry.replaceCameraTrack(CameraTrack(camera.committedFrames.toList(), committed.toList()))
        } else if (committed.size > warpsInGeometry) {
            geometry.extendCameraTrack(camera.committedFrames.subList(warpsInGeometry, committed.size).toList(),
                committed.subList(warpsInGeometry, committed.size).toList())
        }
        warpsInGeometry = committed.size
        val ready = (0 until readyCount).map { waiting.removeFirst().second }
        analysis.append(ready)
    }
}
