// FramePipeline.kt -- every picture the app needs from each camera frame, made
// on the GPU on one thread (the twin of FrameScaler.swift + the capture queue):
//
//   camera (or a decoder, in replay) -> SurfaceTexture -> one draw per output:
//     preview      the whole frame, fitted to the screen
//     master       the whole frame into the HEVC encoder (MasterRecorder)
//     near         960x540, area-filtered, into the near proxy encoder
//     far          the far band at NATIVE resolution, into the far proxy encoder
//     calibration  960x540 read back once, for the tapped corners
//
// Frames are never rotated by the CPU: the activity is locked to landscape, the
// back sensor's own orientation, and a sensor mounted the other way up is
// turned 180 degrees in the shader.
//
// Camera2 tags every buffer with a rotation by SENSOR_ORIENTATION (for a phone
// held in its natural portrait), and SurfaceTexture folds it into the transform
// matrix. Applied as is, it turns the landscape frame a quarter turn and the
// 16:9 draw squashes it, so a pan of the phone slid the picture sideways and
// skewed. For the camera the rotation is dropped (`stripRotation`) and only the
// crop and the GL row flip are kept; a decoder's matrix (replay) is used as is.
package com.build2launch.anyatennis.capture

import android.graphics.SurfaceTexture
import android.opengl.EGLSurface
import android.opengl.GLES20
import android.os.Handler
import android.os.HandlerThread
import android.view.Surface
import com.build2launch.anya2.perception.BgrImage
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/** Draws the current camera frame into the current surface. */
class FrameDrawer internal constructor(
    private val shaders: FrameShaders,
    private val texture: Int,
    val sourceWidth: Int,
    val sourceHeight: Int,
    private val flip: Boolean,
) {
    internal val transform = FloatArray(16)

    /** The whole frame into a `width` x `height` viewport at (x, y). */
    fun full(x: Int, y: Int, width: Int, height: Int) {
        GLES20.glViewport(x, y, width, height)
        shaders.draw(FrameShaders.Kind.FULL, texture, transform, flip, sourceWidth, sourceHeight)
    }

    /** The 960x540 analysis frame. */
    fun near(width: Int = 960, height: Int = 540) {
        GLES20.glViewport(0, 0, width, height)
        shaders.draw(FrameShaders.Kind.NEAR, texture, transform, flip, sourceWidth, sourceHeight,
            scaleX = sourceWidth.toFloat() / width, scaleY = sourceHeight.toFloat() / height)
    }

    /** Source pixels [x, x + width) x [y, y + height), top-left origin, one for one. */
    fun crop(x: Int, y: Int, width: Int, height: Int) {
        GLES20.glViewport(0, 0, width, height)
        shaders.draw(FrameShaders.Kind.CROP, texture, transform, flip, sourceWidth, sourceHeight,
            originX = x.toFloat(), originY = y.toFloat(), cropHeight = height.toFloat())
    }
}

/** Something fed every frame on the pipeline's thread: the recording of one part. */
interface FrameSink {
    fun attach(gl: GlCore)
    fun frame(gl: GlCore, draw: FrameDrawer, timestampNanos: Long)
    fun detach(gl: GlCore)
}

/**
 * `camera`: the input is the camera (not a decoder), whose buffer rotation is
 * ignored: the sensor's own landscape is the picture.
 */
class FramePipeline(val sourceWidth: Int, val sourceHeight: Int, flip: Boolean, private val camera: Boolean = false) : AutoCloseable {
    private val thread = HandlerThread("anya.capture", android.os.Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
    private val handler = Handler(thread.looper)
    private lateinit var gl: GlCore
    private lateinit var drawer: FrameDrawer
    private lateinit var surfaceTexture: SurfaceTexture
    lateinit var inputSurface: Surface
        private set

    private var preview: EGLSurface? = null
    private var previewSize = Pair(0, 0)
    private var sink: FrameSink? = null
    private val grab = AtomicReference<((BgrImage) -> Unit)?>(null)
    /** Called after each frame is drawn (replay paces itself on it). */
    @Volatile var onFrameDrawn: ((Long) -> Unit)? = null

    init {
        onThread {
            gl = GlCore()
            val shaders = FrameShaders()
            val texture = FrameShaders.cameraTexture()
            drawer = FrameDrawer(shaders, texture, sourceWidth, sourceHeight, flip)
            surfaceTexture = SurfaceTexture(texture).apply {
                setDefaultBufferSize(sourceWidth, sourceHeight)
                setOnFrameAvailableListener({ drawFrame() }, handler)
            }
            inputSurface = Surface(surfaceTexture)
        }
    }

    /** Show the camera on `surface` (null: no preview, e.g. the screen is off). */
    fun setPreview(surface: Surface?, width: Int, height: Int) = onThread {
        preview?.let { gl.release(it) }
        preview = null
        if (surface != null && surface.isValid) {
            preview = runCatching { gl.windowSurface(surface) }.getOrNull()
            previewSize = Pair(width, height)
        }
    }

    /** Start (or with null, stop) feeding a recording. Returns once the switch is made on the frame thread. */
    fun setSink(next: FrameSink?) = onThread {
        sink?.detach(gl)
        sink = null
        next?.attach(gl)
        sink = next
    }

    /** The next frame as the 960x540 analysis picture (BGR), or null after `timeoutMs`. */
    fun grabNear(timeoutMs: Long = 3000): BgrImage? {
        val result = AtomicReference<BgrImage?>(null)
        val done = CountDownLatch(1)
        grab.set { result.set(it); done.countDown() }
        done.await(timeoutMs, TimeUnit.MILLISECONDS)
        grab.set(null)
        return result.get()
    }

    /** Deliver the next frame's 960x540 picture to `callback` (on the frame thread). */
    fun requestNear(callback: (BgrImage) -> Unit) { grab.set(callback) }

    private fun drawFrame() {
        surfaceTexture.updateTexImage()
        surfaceTexture.getTransformMatrix(drawer.transform)
        if (camera) stripRotation(drawer.transform)
        val timestamp = surfaceTexture.timestamp
        preview?.let { surface ->
            val (width, height) = previewSize
            runCatching {
                gl.makeCurrent(surface)
                GLES20.glClearColor(0f, 0f, 0f, 1f)
                GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
                val fit = fitRect(width, height, sourceWidth, sourceHeight)
                drawer.full(fit[0], height - fit[1] - fit[3], fit[2], fit[3])
                gl.swap(surface)
            }
        }
        sink?.frame(gl, drawer, timestamp)
        grab.getAndSet(null)?.let { deliver -> deliver(readNear()) }
        onFrameDrawn?.invoke(timestamp)
    }

    /** Render the near picture off screen and read it back as BGR, top row first. */
    private fun readNear(): BgrImage {
        val width = 960
        val height = 540
        gl.makeIdleCurrent()
        val ids = IntArray(2)
        GLES20.glGenTextures(1, ids, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, ids[0])
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, width, height, 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null)
        GLES20.glGenFramebuffers(1, ids, 1)
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, ids[1])
        GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, ids[0], 0)
        drawer.near(width, height)
        val rgba = ByteBuffer.allocateDirect(width * height * 4).order(ByteOrder.nativeOrder())
        GLES20.glReadPixels(0, 0, width, height, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, rgba)
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        GLES20.glDeleteFramebuffers(1, ids, 1)
        GLES20.glDeleteTextures(1, ids, 0)
        val out = BgrImage(width, height)
        val bytes = ByteArray(width * height * 4).also { rgba.get(it) }
        for (row in 0 until height) {
            val from = (height - 1 - row) * width * 4   // GL rows run bottom-up
            val to = row * width * 3
            for (x in 0 until width) {
                out.pixels[to + x * 3] = bytes[from + x * 4 + 2]
                out.pixels[to + x * 3 + 1] = bytes[from + x * 4 + 1]
                out.pixels[to + x * 3 + 2] = bytes[from + x * 4]
            }
        }
        return out
    }

    /**
     * Run `block` on the frame thread and wait for it. After close() it does
     * nothing: the thread is gone, and a post to it would never run, leaving
     * the caller waiting forever (Cancel on the calibrate screen froze the app
     * this way: the camera closed first, then the preview let go of it).
     */
    private fun onThread(block: () -> Unit) {
        if (closed) return
        if (Thread.currentThread() === thread) { block(); return }
        val done = CountDownLatch(1)
        var failure: Throwable? = null
        val posted = handler.post {
            try { if (!closed) block() } catch (error: Throwable) { failure = error } finally { done.countDown() }
        }
        if (!posted) return
        done.await()
        failure?.let { throw it }
    }

    @Volatile private var closed = false

    override fun close() {
        onThread {
            closed = true
            sink?.detach(gl); sink = null
            preview?.let { gl.release(it) }; preview = null
            surfaceTexture.setOnFrameAvailableListener(null)
            inputSurface.release()
            surfaceTexture.release()
            gl.close()
        }
        thread.quitSafely()
    }

    companion object {
        /**
         * Rewrite a SurfaceTexture transform (column-major 4x4) in place so it
         * keeps the crop and the GL row flip but no rotation or mirror: the
         * buffer comes out as the sensor wrote it, row 0 at the top. The
         * sampled rectangle is the one the original matrix covers.
         */
        fun stripRotation(m: FloatArray) {
            var sMin = Float.MAX_VALUE; var sMax = -Float.MAX_VALUE
            var tMin = Float.MAX_VALUE; var tMax = -Float.MAX_VALUE
            for (u in 0..1) for (v in 0..1) {
                val s = m[0] * u + m[4] * v + m[12]
                val t = m[1] * u + m[5] * v + m[13]
                sMin = minOf(sMin, s); sMax = maxOf(sMax, s)
                tMin = minOf(tMin, t); tMax = maxOf(tMax, t)
            }
            m.fill(0f)
            m[0] = sMax - sMin; m[12] = sMin     // s = sMin + u * width
            m[5] = tMin - tMax; m[13] = tMax     // t = tMax - v * height (row 0 at the top)
            m[10] = 1f; m[15] = 1f
        }

        /** [x, y-from-top, width, height] of a source-aspect picture fitted inside a view. */
        fun fitRect(viewWidth: Int, viewHeight: Int, sourceWidth: Int, sourceHeight: Int): IntArray {
            val scale = minOf(viewWidth.toDouble() / sourceWidth, viewHeight.toDouble() / sourceHeight)
            val width = (sourceWidth * scale).toInt()
            val height = (sourceHeight * scale).toInt()
            return intArrayOf((viewWidth - width) / 2, (viewHeight - height) / 2, width, height)
        }
    }
}
