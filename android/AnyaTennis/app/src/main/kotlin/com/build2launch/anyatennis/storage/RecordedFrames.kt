// RecordedFrames.kt -- frames of a recorded match to tap the court on
// (RecordedFrames.swift's twin): the 960x540 analysis frames of the near proxy,
// decoded exactly as analysis reads them (BT.601), so the tapped frame can be
// the camera track's reference as it is.
package com.build2launch.anyatennis.storage

import android.graphics.Bitmap
import com.build2launch.anya2.perception.BgrImage
import com.build2launch.anya2.perception.PerceiveRules
import com.build2launch.anyatennis.analysis.ProxySegmentReader
import java.io.File
import kotlin.math.abs

object RecordedFrames {
    /** The segments that can show a frame, in timeline order. */
    fun segments(manifest: MatchManifest): List<MatchManifest.Segment> =
        manifest.segments.filter { it.count > 0 }.sortedBy { it.index }

    /** The first readable frame of `segment`: (its source frame, pixels). Blocking. */
    fun firstFrame(manifest: MatchManifest, segment: MatchManifest.Segment): Pair<Int, BgrImage>? {
        val (stride, poseFPS) = PerceiveRules.stride(manifest.sourceFPS)
        return ProxySegmentReader(File(MatchStore.folder(manifest.id), segment.nearFile), poseFPS).use { reader ->
            val (index, pixels) = reader.next() ?: return null
            if (index >= segment.count) null else Pair(segment.firstSourceFrame + index * stride, pixels)
        }
    }

    /** The recorded frame nearest source frame `wanted`. Blocking. */
    fun frame(manifest: MatchManifest, wanted: Int): Pair<Int, BgrImage>? {
        val (stride, poseFPS) = PerceiveRules.stride(manifest.sourceFPS)
        val all = segments(manifest)
        val segment = all.lastOrNull { it.firstSourceFrame <= wanted } ?: all.firstOrNull() ?: return null
        return ProxySegmentReader(File(MatchStore.folder(manifest.id), segment.nearFile), poseFPS).use { reader ->
            var best: Pair<Int, BgrImage>? = null
            while (true) {
                val (index, pixels) = reader.next() ?: break
                if (index >= segment.count) break
                val sample = segment.firstSourceFrame + index * stride
                if (best == null || abs(sample - wanted) < abs(best.first - wanted)) best = Pair(sample, pixels)
                if (sample >= wanted) break
            }
            best
        }
    }

    /** For display. */
    fun bitmap(frame: BgrImage): Bitmap {
        val p = frame.pixels
        val colours = IntArray(frame.width * frame.height) { i ->
            0xFF shl 24 or ((p[i * 3 + 2].toInt() and 0xFF) shl 16) or ((p[i * 3 + 1].toInt() and 0xFF) shl 8) or (p[i * 3].toInt() and 0xFF)
        }
        return Bitmap.createBitmap(colours, frame.width, frame.height, Bitmap.Config.ARGB_8888)
    }
}
