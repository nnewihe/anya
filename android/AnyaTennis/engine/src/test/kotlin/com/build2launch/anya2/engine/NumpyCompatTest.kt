package com.build2launch.anya2.engine

import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class NumpyCompatTest {
    @Test fun pythonRoundIsHalfToEven() {
        assertEquals(10, pythonRound(10.5))
        assertEquals(12, pythonRound(11.5))
        assertEquals(10, pythonRound(0.7 * 15))   // READY_WIN_S at 15 Hz
        assertEquals(0, pythonRound(-0.5))
    }

    @Test fun convolveSameCentresEvenWidthsLeft() {
        // numpy: np.convolve([1,2,3,4,5], np.ones(4), "same") == [3, 6, 10, 14, 12]
        assertContentEquals(doubleArrayOf(3.0, 6.0, 10.0, 14.0, 12.0), convolveSameOnes(doubleArrayOf(1.0, 2.0, 3.0, 4.0, 5.0), 4))
    }

    @Test fun percentileMatchesNumpyLinear() {
        // numpy: np.percentile([3, 1, 4, 1, 5, 9, 2, 6], 90) == 6.9
        assertEquals(6.9, percentile(doubleArrayOf(3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0), 90.0), 1e-12)
        assertEquals(2.0, median(doubleArrayOf(3.0, 1.0, 4.0, 1.0)))
    }

    @Test fun fmaxIgnoresNaN() {
        assertEquals(2.0, fmaxNaN(Double.NaN, 2.0))
        assertTrue(fmaxNaN(Double.NaN, Double.NaN).isNaN())
    }

    @Test fun swiftMaxKeepsTheFirstArgumentWhenTheSecondIsNaN() {
        assertEquals(1.0, smax(1.0, Double.NaN))
        assertTrue(smax(Double.NaN, 1.0).isNaN())
    }

    @Test fun walkingModelLoadsFromTheSharedResource() {
        val model = WalkingModel.bundled()
        assertEquals(373, model.feature_names.size)
        assertEquals(2, model.post_stride)
    }
}
