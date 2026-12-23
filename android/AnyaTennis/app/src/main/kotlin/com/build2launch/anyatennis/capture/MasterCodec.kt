// MasterCodec.kt -- which encoder records the master. HEVC when the phone has
// an encoder that can do the size at 30 fps, else H.264 at 1.5x the bit rate
// (about the same picture). Not every phone has an HEVC encoder at all:
// createEncoderByType("video/hevc") failed with NAME_NOT_FOUND on one, so the
// encoder is looked up by what it can do, never assumed.
//
// Order: hardware HEVC, hardware H.264, then software HEVC, software H.264. A
// hardware H.264 encoder beats a software HEVC one, which can't keep up at 30 fps.
// Encoders that claim the size AND the frame rate go first. Frame-rate claims
// are often conservative (the emulator's encoders deny 1080p60 and record it),
// so one that claims only the size is still tried after them. Null only when
// no encoder takes the size at all.
package com.build2launch.anyatennis.capture

import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat

object MasterCodec {
    /** The encoder `name` (for MediaCodec.createByCodecName), its `mime`, the bit rate to ask for, and an H.264 `profile` if one is set. */
    data class Choice(val name: String, val mime: String, val bitRate: Int, val avcHighProfile: Boolean = false)

    /** What one encoder offers, for `pick` (pure, so the JVM tests can check it). */
    data class Candidate(val name: String, val mime: String, val hardware: Boolean, val fits: Boolean,
                         val avcHigh: Boolean = false, val fitsSize: Boolean = fits)

    private const val HEVC = MediaFormat.MIMETYPE_VIDEO_HEVC
    private const val AVC = MediaFormat.MIMETYPE_VIDEO_AVC

    /** The master encoder for `width` x `height` at `fps`, or null if this phone has none. */
    fun choose(width: Int, height: Int, fps: Int, hevcBitRate: Int): Choice? = runCatching {
        val candidates = MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos
            .filter { it.isEncoder && !it.isAlias }
            .flatMap { info ->
                info.supportedTypes.filter { it.equals(HEVC, true) || it.equals(AVC, true) }.map { type ->
                    val caps = info.getCapabilitiesForType(type)
                    val video = caps.videoCapabilities
                    Candidate(info.name, type.lowercase(), info.isHardwareAccelerated,
                        fits = video != null && video.areSizeAndRateSupported(width, height, fps.toDouble()),
                        avcHigh = caps.profileLevels.any { it.profile == MediaCodecInfo.CodecProfileLevel.AVCProfileHigh },
                        fitsSize = video != null && video.isSizeSupported(width, height))
                }
            }
        pick(candidates, hevcBitRate)
    }.getOrNull()

    fun pick(candidates: List<Candidate>, hevcBitRate: Int): Choice? {
        val order = listOf(true to HEVC, true to AVC, false to HEVC, false to AVC)
        val passes = listOf<(Candidate) -> Boolean>({ it.fits }, { it.fitsSize })
        for (pass in passes) for ((hardware, mime) in order) {
            val found = candidates.firstOrNull { pass(it) && it.hardware == hardware && it.mime == mime } ?: continue
            return if (mime == HEVC) Choice(found.name, HEVC, hevcBitRate)
            else Choice(found.name, AVC, hevcBitRate / 2 * 3, avcHighProfile = found.avcHigh)
        }
        return null
    }
}
