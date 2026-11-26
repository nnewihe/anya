// CameraPreview.kt -- the frame pipeline's picture on screen, fitted (16:9) inside
// the view, plus the mapping between view pixels and analysis pixels (960x540)
// that taps and overlays use.
package com.build2launch.anyatennis.screens

import android.view.SurfaceHolder
import android.view.SurfaceView
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.viewinterop.AndroidView
import com.build2launch.anyatennis.capture.FramePipeline

@Composable
fun CameraPreview(pipeline: FramePipeline?, modifier: Modifier = Modifier) {
    AndroidView(
        modifier = modifier.fillMaxSize(),
        factory = { context ->
            SurfaceView(context).apply {
                holder.addCallback(object : SurfaceHolder.Callback {
                    override fun surfaceCreated(holder: SurfaceHolder) {}
                    override fun surfaceChanged(holder: SurfaceHolder, format: Int, width: Int, height: Int) {
                        (tag as? FramePipeline)?.setPreview(holder.surface, width, height)
                    }
                    override fun surfaceDestroyed(holder: SurfaceHolder) { (tag as? FramePipeline)?.setPreview(null, 0, 0) }
                })
            }
        },
        update = { view ->
            if (view.tag !== pipeline) {
                (view.tag as? FramePipeline)?.setPreview(null, 0, 0)
                view.tag = pipeline
                val frame = view.holder.surfaceFrame
                if (pipeline != null && view.holder.surface.isValid) pipeline.setPreview(view.holder.surface, frame.width(), frame.height())
            }
        },
    )
    DisposableEffect(pipeline) { onDispose { pipeline?.setPreview(null, 0, 0) } }
}

/** View pixels <-> analysis pixels for a 16:9 picture fitted in a view of `size`. */
class PreviewMapping(private val size: IntSize) {
    private val fit = FramePipeline.fitRect(size.width, size.height, 960, 540)
    private val scale = fit[2] / 960f

    fun toAnalysis(point: Offset): Offset =
        Offset(((point.x - fit[0]) / scale).coerceIn(0f, 959f), ((point.y - fit[1]) / scale).coerceIn(0f, 539f))

    fun toView(x: Double, y: Double): Offset = Offset(fit[0] + x.toFloat() * scale, fit[1] + y.toFloat() * scale)
}
