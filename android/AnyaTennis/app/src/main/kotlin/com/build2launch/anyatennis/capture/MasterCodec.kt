// MasterCodec.kt -- which encoders to try for the master, best first. HEVC where
// the phone has it, else H.264 at 1.5x the bit rate (about the same picture).
//
// What an encoder SAYS it can do only orders the list; MasterRecorder tries
// them in turn and keeps the first that configures and starts. Two phones
// showed why nothing may be refused on a claim alone:
//   - one had no HEVC encoder at all (createEncoderByType: NAME_NOT_FOUND)
//   - a cheap TCL's encoders claimed no 1080p (0.2.4 refused to record), as
//     encoders that report a 16-row height alignment do: 1080 is not a
//     multiple of 16, yet they record 1080p
// Frame-rate claims are conservative too (the emulator's deny 1080p60 and record it).
//
// Order: claims the size and rate, then the size, then neither; within each,
// hardware before software and HEVC before H.264.
package com.build2launch.anyatennis.capture

import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.util.Log

object MasterCodec {
    /** An encoder to try: `name` for MediaCodec.createByCodecName, its `mime`, the bit rate to ask for, and whether to ask for H.264 High. */
    data class Choice(val name: String, val mime: String, val bitRate: Int, val avcHighProfile: Boolean = false)

    /** What one encoder says it offers, for `rank` (pure, so the JVM tests can check it). */
    data class Candidate(val name: String, val mime: String, val hardware: Boolean, val fits: Boolean,
                         val avcHigh: Boolean = false, val fitsSize: Boolean = fits)

    private const val TAG = "AnyaMaster"
    private const val HEVC = MediaFormat.MIMETYPE_VIDEO_HEVC
    private const val AVC = MediaFormat.MIMETYPE_VIDEO_AVC

    /** The encoders to try for `width` x `height` at `fps`, best first (empty only if the phone lists none). */
    fun candidates(width: Int, height: Int, fps: Int, hevcBitRate: Int): List<Choice> {
        val infos = runCatching { MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos.toList() }
            .getOrElse { Log.w(TAG, "the codec list failed", it); emptyList() }
        val offered = infos.filter { it.isEncoder && !it.isAlias }.flatMap { info ->
            info.supportedTypes.filter { it.equals(HEVC, true) || it.equals(AVC, true) }.map { type ->
                // One encoder's capabilities failing must not hide the others.
                runCatching {
                    val caps = info.getCapabilitiesForType(type)
                    val video = caps.videoCapabilities
                    Candidate(info.name, type.lowercase(), info.isHardwareAccelerated,
                        fits = video != null && video.areSizeAndRateSupported(width, height, fps.toDouble()),
                        avcHigh = caps.profileLevels.any { it.profile == MediaCodecInfo.CodecProfileLevel.AVCProfileHigh },
                        fitsSize = video != null && video.isSizeSupported(width, height))
                }.getOrElse { Candidate(info.name, type.lowercase(), runCatching { info.isHardwareAccelerated }.getOrDefault(false), fits = false) }
            }
        }
        Log.i(TAG, "encoders for ${width}x$height@$fps: " + offered.joinToString { "${it.name}(${it.mime.removePrefix("video/")}${if (it.hardware) ",hw" else ""}${if (it.fits) ",fits" else if (it.fitsSize) ",size" else ""})" })
        return rank(offered, hevcBitRate)
    }

    fun rank(offered: List<Candidate>, hevcBitRate: Int): List<Choice> =
        offered.sortedWith(compareBy<Candidate>(
            { if (it.fits) 0 else if (it.fitsSize) 1 else 2 },
            { if (it.hardware) 0 else 1 },
            { if (it.mime == HEVC) 0 else 1 },
        )).map {
            if (it.mime == HEVC) Choice(it.name, HEVC, hevcBitRate)
            else Choice(it.name, AVC, hevcBitRate / 2 * 3, avcHighProfile = it.avcHigh)
        }
}
