// Decode, greyscale and letterbox against the tools Python itself uses
// (tools/make_perception_fixtures.py): cv2.VideoCapture, cv2.cvtColor and
// Ultralytics' LetterBox. Every byte must match.
package com.build2launch.anya2.perception

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.jupiter.api.Assumptions.assumeTrue

class BitExactFixturesTest {
    private class Fixture(val dir: File) {
        val meta = Json.parseToJsonElement(File(dir, "meta.json").readText()).jsonObject
        val bytes = File(dir, "frames.bin").readBytes()
        val width = meta.getValue("width").jsonPrimitive.int
        val height = meta.getValue("height").jsonPrimitive.int
        val fullRange = meta.getValue("range").jsonPrimitive.content == "full"
        val imageSize = meta.getValue("image_size").jsonPrimitive.int
        val frames = meta.getValue("frames").jsonArray.map { it.jsonObject }
        fun blob(frame: Int, key: String): ByteArray {
            val entry = frames[frame].getValue(key).jsonObject
            val offset = entry.getValue("offset").jsonPrimitive.int
            return bytes.copyOfRange(offset, offset + entry.getValue("count").jsonPrimitive.int)
        }
    }

    private fun fixtures(): List<Fixture> {
        val roots = System.getenv("ANYA2_PERCEPTION_FIXTURES").orEmpty().split(":").filter { it.isNotEmpty() }
        assumeTrue(roots.isNotEmpty(), "set ANYA2_PERCEPTION_FIXTURES to make_perception_fixtures.py output (':'-separated)")
        return roots.flatMap { root -> (File(root).listFiles() ?: emptyArray()).filter { File(it, "meta.json").exists() }.map { Fixture(it) } }
    }

    private fun assertBytes(want: ByteArray, got: ByteArray, label: String) {
        assertEquals(want.size, got.size, "$label length")
        val diffs = want.indices.count { want[it] != got[it] }
        val first = want.indices.firstOrNull { want[it] != got[it] }
        assertEquals(0, diffs, "$label: $diffs bytes differ, first at $first")
    }

    @Test fun decodeGrayscaleAndLetterboxMatchPython() {
        for (fixture in fixtures()) {
            val converter = SwscaleBt601(fixture.fullRange)
            for (k in fixture.frames.indices) {
                val label = "${fixture.dir.name} frame $k"
                val bgr = BgrImage(fixture.width, fixture.height,
                    converter.toBgr(YuvPlanes.i420(fixture.width, fixture.height, fixture.blob(k, "yuv"))))
                assertBytes(fixture.blob(k, "bgr"), bgr.pixels, "$label decode")
                assertBytes(fixture.blob(k, "gray"), grayscale(bgr).pixels, "$label grayscale")
                val geometry = LetterboxGeometry(fixture.width, fixture.height, fixture.imageSize)
                val shape = fixture.frames[k].getValue("letterbox_shape").jsonArray.map { it.jsonPrimitive.int }
                assertEquals(listOf(geometry.inputHeight, geometry.inputWidth, 3), shape, "$label letterbox shape")
                assertBytes(fixture.blob(k, "letterbox"), letterbox(bgr, geometry).pixels, "$label letterbox")
            }
        }
    }
}
