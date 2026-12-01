// GlCore.kt -- the EGL context the frame pipeline draws with, and the three
// shaders that make every picture the app needs from one camera texture.
// EGL_RECORDABLE_ANDROID: the window surfaces include video encoders' inputs.
package com.build2launch.anyatennis.capture

import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.view.Surface
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

class GlCore {
    val display: EGLDisplay = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
    private val config: EGLConfig
    val context: EGLContext
    private val idle: EGLSurface

    init {
        val version = IntArray(2)
        check(EGL14.eglInitialize(display, version, 0, version, 1)) { "eglInitialize failed" }
        val attributes = intArrayOf(
            EGL14.EGL_RED_SIZE, 8, EGL14.EGL_GREEN_SIZE, 8, EGL14.EGL_BLUE_SIZE, 8, EGL14.EGL_ALPHA_SIZE, 8,
            EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
            EGL_RECORDABLE_ANDROID, 1,
            EGL14.EGL_SURFACE_TYPE, EGL14.EGL_WINDOW_BIT or EGL14.EGL_PBUFFER_BIT,
            EGL14.EGL_NONE,
        )
        val configs = arrayOfNulls<EGLConfig>(1)
        val count = IntArray(1)
        check(EGL14.eglChooseConfig(display, attributes, 0, configs, 0, 1, count, 0) && count[0] > 0) { "no recordable EGL config" }
        config = configs[0]!!
        context = EGL14.eglCreateContext(display, config, EGL14.EGL_NO_CONTEXT,
            intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE), 0)
        check(context != EGL14.EGL_NO_CONTEXT) { "eglCreateContext failed" }
        idle = EGL14.eglCreatePbufferSurface(display, config, intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE), 0)
        makeCurrent(idle)
    }

    fun windowSurface(surface: Surface): EGLSurface {
        val made = EGL14.eglCreateWindowSurface(display, config, surface, intArrayOf(EGL14.EGL_NONE), 0)
        check(made != EGL14.EGL_NO_SURFACE) { "eglCreateWindowSurface failed: ${EGL14.eglGetError()}" }
        return made
    }

    fun makeCurrent(surface: EGLSurface) {
        check(EGL14.eglMakeCurrent(display, surface, surface, context)) { "eglMakeCurrent failed: ${EGL14.eglGetError()}" }
    }

    fun makeIdleCurrent() = makeCurrent(idle)

    /** Presentation time (ns) of the next swap on an encoder surface. */
    fun present(surface: EGLSurface, nanoseconds: Long): Boolean {
        EGLExt.eglPresentationTimeANDROID(display, surface, nanoseconds)
        return EGL14.eglSwapBuffers(display, surface)
    }

    fun swap(surface: EGLSurface): Boolean = EGL14.eglSwapBuffers(display, surface)

    fun release(surface: EGLSurface) {
        makeIdleCurrent()
        EGL14.eglDestroySurface(display, surface)
    }

    fun close() {
        EGL14.eglMakeCurrent(display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT)
        EGL14.eglDestroySurface(display, idle)
        EGL14.eglDestroyContext(display, context)
        EGL14.eglTerminate(display)
    }

    companion object {
        private const val EGL_RECORDABLE_ANDROID = 0x3142
    }
}

/**
 * The camera texture drawn three ways. Texture coordinates follow
 * SurfaceTexture's convention (origin bottom-left, `transform` applied), so a
 * full-surface draw comes out upright on a window or encoder surface.
 *
 *   FULL   the whole frame (master recording, preview)
 *   NEAR   the whole frame scaled down with an area filter: four bilinear taps,
 *          each at the corner of a 2x2 pixel block, average a 4x4 block exactly
 *          when scaling 3840x2160 to 960x540, so court lines do not alias
 *   CROP   a rectangle of source pixels, pixel for pixel (the far band)
 */
class FrameShaders {
    enum class Kind { FULL, NEAR, CROP }

    private val programs = HashMap<Kind, Program>()
    private val quad: FloatBuffer = ByteBuffer.allocateDirect(8 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
        put(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)); position(0)
    }

    private class Program(val id: Int) {
        val position = GLES20.glGetAttribLocation(id, "aPosition")
        val transform = GLES20.glGetUniformLocation(id, "uTransform")
        val texture = GLES20.glGetUniformLocation(id, "sTexture")
        val flip = GLES20.glGetUniformLocation(id, "uFlip")
        val sourceSize = GLES20.glGetUniformLocation(id, "uSourceSize")
        val scale = GLES20.glGetUniformLocation(id, "uScale")
        val origin = GLES20.glGetUniformLocation(id, "uOrigin")
        val height = GLES20.glGetUniformLocation(id, "uHeight")
    }

    init {
        programs[Kind.FULL] = Program(link(VERTEX, FRAGMENT_FULL))
        programs[Kind.NEAR] = Program(link(VERTEX, FRAGMENT_NEAR))
        programs[Kind.CROP] = Program(link(VERTEX, FRAGMENT_CROP))
    }

    /**
     * Draw into the current surface's viewport. `sourceWidth/Height`: the camera
     * frame. NEAR: `scale` = source px per output px. CROP: `originX/Y` = the
     * rectangle's top-left in source px, `cropHeight` its height.
     */
    fun draw(kind: Kind, texture: Int, transform: FloatArray, flip: Boolean, sourceWidth: Int, sourceHeight: Int,
             scaleX: Float = 1f, scaleY: Float = 1f, originX: Float = 0f, originY: Float = 0f, cropHeight: Float = 0f) {
        val program = programs.getValue(kind)
        GLES20.glUseProgram(program.id)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, texture)
        GLES20.glUniform1i(program.texture, 0)
        GLES20.glUniformMatrix4fv(program.transform, 1, false, transform, 0)
        GLES20.glUniform1f(program.flip, if (flip) 1f else 0f)
        if (program.sourceSize >= 0) GLES20.glUniform2f(program.sourceSize, sourceWidth.toFloat(), sourceHeight.toFloat())
        if (program.scale >= 0) GLES20.glUniform2f(program.scale, scaleX, scaleY)
        if (program.origin >= 0) GLES20.glUniform2f(program.origin, originX, originY)
        if (program.height >= 0) GLES20.glUniform1f(program.height, cropHeight)
        GLES20.glEnableVertexAttribArray(program.position)
        GLES20.glVertexAttribPointer(program.position, 2, GLES20.GL_FLOAT, false, 0, quad)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        GLES20.glDisableVertexAttribArray(program.position)
    }

    companion object {
        fun cameraTexture(): Int {
            val ids = IntArray(1)
            GLES20.glGenTextures(1, ids, 0)
            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, ids[0])
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
            return ids[0]
        }

        private fun compile(type: Int, source: String): Int {
            val shader = GLES20.glCreateShader(type)
            GLES20.glShaderSource(shader, source)
            GLES20.glCompileShader(shader)
            val ok = IntArray(1)
            GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, ok, 0)
            check(ok[0] != 0) { "shader: " + GLES20.glGetShaderInfoLog(shader) }
            return shader
        }

        private fun link(vertex: String, fragment: String): Int {
            val program = GLES20.glCreateProgram()
            GLES20.glAttachShader(program, compile(GLES20.GL_VERTEX_SHADER, vertex))
            GLES20.glAttachShader(program, compile(GLES20.GL_FRAGMENT_SHADER, fragment))
            GLES20.glLinkProgram(program)
            val ok = IntArray(1)
            GLES20.glGetProgramiv(program, GLES20.GL_LINK_STATUS, ok, 0)
            check(ok[0] != 0) { "program: " + GLES20.glGetProgramInfoLog(program) }
            return program
        }

        private const val VERTEX = """
            attribute vec2 aPosition;
            varying vec2 vUV;
            void main() {
                vUV = aPosition * 0.5 + 0.5;
                gl_Position = vec4(aPosition, 0.0, 1.0);
            }
        """

        // uFlip: the sensor is mounted upside down (SENSOR_ORIENTATION 270), so
        // the landscape picture is rotated 180 degrees.
        private const val SAMPLE = """
            #extension GL_OES_EGL_image_external : require
            precision highp float;
            uniform samplerExternalOES sTexture;
            uniform mat4 uTransform;
            uniform float uFlip;
            vec4 sampleAt(vec2 uv) {
                uv = mix(uv, vec2(1.0) - uv, uFlip);
                return texture2D(sTexture, (uTransform * vec4(uv, 0.0, 1.0)).xy);
            }
        """

        private const val FRAGMENT_FULL = SAMPLE + """
            varying vec2 vUV;
            void main() { gl_FragColor = sampleAt(vUV); }
        """

        private const val FRAGMENT_NEAR = SAMPLE + """
            uniform vec2 uSourceSize;
            uniform vec2 uScale;
            void main() {
                vec2 centre = gl_FragCoord.xy * uScale;
                vec2 d = uScale * 0.25;
                vec4 sum = sampleAt((centre + vec2(-d.x, -d.y)) / uSourceSize)
                         + sampleAt((centre + vec2( d.x, -d.y)) / uSourceSize)
                         + sampleAt((centre + vec2(-d.x,  d.y)) / uSourceSize)
                         + sampleAt((centre + vec2( d.x,  d.y)) / uSourceSize);
                gl_FragColor = sum * 0.25;
            }
        """

        // Output pixel (x, row from top r) is source pixel (originX + x, originY + r).
        private const val FRAGMENT_CROP = SAMPLE + """
            uniform vec2 uSourceSize;
            uniform vec2 uOrigin;
            uniform float uHeight;
            void main() {
                vec2 fromTopLeft = vec2(uOrigin.x + gl_FragCoord.x, uOrigin.y + uHeight - gl_FragCoord.y);
                gl_FragColor = sampleAt(vec2(fromTopLeft.x / uSourceSize.x, 1.0 - fromTopLeft.y / uSourceSize.y));
            }
        """
    }
}
