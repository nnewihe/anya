// CalibrationFrame.kt -- the 960x540 frame the court corners were tapped on
// (CalibrationFrame.swift's twin). Camera registration matches every later
// frame against it, so it is kept for the whole match:
//   calibration.gray   the greyscale bytes registration uses (cv2-exact weights)
//   calibration.png    the colour frame, for showing the user
package com.build2launch.anyatennis.storage

import android.graphics.Bitmap
import com.build2launch.anya2.perception.BgrImage
import com.build2launch.anya2.perception.GrayImage
import com.build2launch.anya2.perception.grayscale
import java.io.IOException

object CalibrationFrame {
    const val WIDTH = 960
    const val HEIGHT = 540

    fun save(frame: BgrImage, matchID: String) {
        require(frame.width == WIDTH && frame.height == HEIGHT)
        MatchStore.file("calibration.gray", matchID).writeBytes(grayscale(frame).pixels)
        val colours = IntArray(WIDTH * HEIGHT) { i ->
            val p = frame.pixels
            0xFF shl 24 or ((p[i * 3 + 2].toInt() and 0xFF) shl 16) or ((p[i * 3 + 1].toInt() and 0xFF) shl 8) or
                (p[i * 3].toInt() and 0xFF)
        }
        val bitmap = Bitmap.createBitmap(colours, WIDTH, HEIGHT, Bitmap.Config.ARGB_8888)
        MatchStore.file("calibration.png", matchID).outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
        bitmap.recycle()
    }

    fun load(matchID: String): GrayImage {
        val data = MatchStore.file("calibration.gray", matchID).readBytes()
        if (data.size != WIDTH * HEIGHT) throw IOException("calibration frame is damaged")
        return GrayImage(WIDTH, HEIGHT, data)
    }
}
