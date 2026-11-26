package com.build2launch.anya2.perception

import kotlin.test.Test
import kotlin.test.assertEquals

class PoseDecodeTest {
    /** One cell lit at (row 4, column 3) of the stride-8 map; every other cell scores ~0. */
    private class OneCell(override val stride: Int, private val lit: Boolean) : RawPoseMap {
        override val height = 6
        override val width = 8
        override fun value(channel: Int, row: Int, column: Int): Double {
            val here = lit && row == 4 && column == 3
            return when {
                channel == 64 -> if (here) 3.0 else -20.0
                channel < 64 -> if (here && channel % 16 == 2) 30.0 else 0.0   // every side: bin 2
                else -> 0.0
            }
        }
    }

    @Test fun decodesABoxAndMapsItBackToTheSource() {
        val geometry = LetterboxGeometry(960, 540, 640)   // gain 2/3, 640 x 360 resized, 12 px pad top and bottom
        val people = decodePeople(listOf(OneCell(8, true), OneCell(16, false), OneCell(32, false)), geometry)
        assertEquals(1, people.size)
        val p = people[0]
        // cell centre (3.5, 4.5) -+ 2 bins, x 8 px, minus the pad, then / gain 2/3
        assertEquals((1.5 * 8) * 1.5, p.box.x1, 1e-9)
        assertEquals((2.5 * 8 - 12) * 1.5, p.box.y1, 1e-9)
        assertEquals((5.5 * 8) * 1.5, p.box.x2, 1e-9)
        assertEquals((6.5 * 8 - 12) * 1.5, p.box.y2, 1e-9)
        assertEquals(1 / (1 + Math.exp(-3.0)), p.confidence, 1e-12)
        assertEquals((0.0 + 3.0) * 8 * 1.5, p.keypoints[0], 1e-9)   // offset 0: centre - 0.5
    }
}
