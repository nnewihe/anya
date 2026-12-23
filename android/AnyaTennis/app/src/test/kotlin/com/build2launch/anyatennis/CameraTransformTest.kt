// FramePipeline.stripRotation on the matrices SurfaceTexture really hands out:
// built here the way Android's GLConsumer::computeTransformMatrix builds them
// (the buffer's transform hint first, then the crop, then the GL row flip).
package com.build2launch.anyatennis

import com.build2launch.anyatennis.capture.FramePipeline
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Test

class CameraTransformTest {
    private val flipH = floatArrayOf(-1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f, 1f, 0f, 0f, 1f)
    private val flipV = floatArrayOf(1f, 0f, 0f, 0f, 0f, -1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 1f, 0f, 1f)
    private val rot90 = floatArrayOf(0f, 1f, 0f, 0f, -1f, 0f, 0f, 0f, 0f, 0f, 1f, 0f, 1f, 0f, 0f, 1f)
    private val identity = floatArrayOf(1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f)

    /** Column-major a * b. */
    private fun times(a: FloatArray, b: FloatArray) = FloatArray(16) { i ->
        val col = i / 4; val row = i % 4
        (0 until 4).sumOf { k -> (a[k * 4 + row] * b[col * 4 + k]).toDouble() }.toFloat()
    }

    /** A crop that trims half a texel off each side of a 3840x2160 buffer, as GLConsumer does. */
    private val crop = floatArrayOf(
        1f - 1f / 3840, 0f, 0f, 0f,
        0f, 1f - 1f / 2160, 0f, 0f,
        0f, 0f, 1f, 0f,
        0.5f / 3840, 0.5f / 2160, 0f, 1f)

    private fun surfaceTexture(hint: FloatArray) = times(flipV, times(crop, hint))

    private fun stripped(m: FloatArray) = m.copyOf().also { FramePipeline.stripRotation(it) }

    @Test fun `sensor at 90 degrees comes out as the unrotated buffer`() {
        assertArrayEquals(surfaceTexture(identity), stripped(surfaceTexture(rot90)), 1e-6f)
    }

    @Test fun `sensor at 270 degrees comes out as the unrotated buffer`() {
        val rot270 = times(rot90, times(flipV, flipH))
        assertArrayEquals(surfaceTexture(identity), stripped(surfaceTexture(rot270)), 1e-6f)
    }

    @Test fun `a matrix with no rotation is left alone`() {
        assertArrayEquals(surfaceTexture(identity), stripped(surfaceTexture(identity)), 1e-6f)
    }
}
