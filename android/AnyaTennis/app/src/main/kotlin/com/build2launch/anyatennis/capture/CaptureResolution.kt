// CaptureResolution.kt -- the sizes a match can be recorded at (CaptureResolution in
// CameraSession.swift's twin), with what each costs. Pure Kotlin, so the JVM
// tests can check the mapping.
//
//   4K      3840x2160, HEVC master at 25 Mbps   the default: the far player is
//                                               small, and 4K keeps him readable
//   1080p   1920x1080, HEVC master at 10 Mbps   less storage, a harder far player
//
// The proxies are the same at both: the 960x540 near stream (4 Mbps) and, when
// the court is marked before recording, the far band at native resolution
// (up to 5 Mbps; smaller at 1080p because the band is).
package com.build2launch.anyatennis.capture

import kotlin.math.abs

enum class CaptureResolution(
    /** What AppSettings stores. */
    val key: String,
    val width: Int,
    val height: Int,
    /** The HEVC master's bit rate. */
    val masterBitRate: Int,
    val label: String,
) {
    UHD_4K("uhd4k", 3840, 2160, 25_000_000, "4K"),
    FHD_1080("fhd1080", 1920, 1080, 10_000_000, "1080p");

    /** The other size: the fallback when the camera can't do this one. */
    val other: CaptureResolution get() = if (this == UHD_4K) FHD_1080 else UHD_4K

    /** About what a match takes an hour, master plus proxies, in GB (the same figures as iOS). */
    val gigabytesPerHour: Int get() = if (this == UHD_4K) 15 else 8

    /** The free space needed to start recording: about 40 minutes' worth (10 GB at 4K, as before). */
    val minimumFreeBytes: Long get() = gigabytesPerHour * 2_000_000_000L / 3

    companion object {
        val DEFAULT = UHD_4K

        /** A stored key, or the default for anything else (nothing stored, an older build's value). */
        fun from(key: String?): CaptureResolution = entries.firstOrNull { it.key == key } ?: DEFAULT

        /** The size a recording of `width` x `height` was made at (the nearest, for a replayed file of another size). */
        fun forSource(width: Int, height: Int): CaptureResolution =
            entries.minBy { abs(it.width.toLong() * it.height - width.toLong() * height) }

        /** `wanted` if the camera can record it, else the other size if it can, else null. */
        fun pick(wanted: CaptureResolution, supported: Set<CaptureResolution>): CaptureResolution? =
            wanted.takeIf { it in supported } ?: wanted.other.takeIf { it in supported }
    }
}
