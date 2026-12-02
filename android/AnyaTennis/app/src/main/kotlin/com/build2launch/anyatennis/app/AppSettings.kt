// AppSettings.kt -- the user's choices on the Settings screen (AppSettings.swift's
// twin), kept in SharedPreferences("settings") with the iOS key names:
//
//   courtTiming   before | after       when the court corners are tapped (default before)
//   resolution    uhd4k | fhd1080      what new matches record at (default uhd4k)
//
// A match takes both when it is created and keeps them: changing a setting never
// changes a match already started (its manifest says which it is).
package com.build2launch.anyatennis.app

import android.content.Context
import androidx.compose.runtime.mutableStateOf
import com.build2launch.anyatennis.capture.CaptureResolution

/** When the four court corners are tapped. */
enum class CourtTiming(val key: String) {
    /** On the live preview before recording: the whole analysis runs while the match is played. */
    BEFORE("before"),
    /** On a frame of the recording after Stop: only the near pass runs while recording. */
    AFTER("after");

    companion object {
        val DEFAULT = BEFORE

        fun from(key: String?): CourtTiming = entries.firstOrNull { it.key == key } ?: DEFAULT
    }
}

class AppSettings(context: Context) {
    private val prefs = context.getSharedPreferences(FILE, Context.MODE_PRIVATE)
    private val timingState = mutableStateOf(CourtTiming.from(prefs.getString(COURT_TIMING, null)))
    private val resolutionState = mutableStateOf(CaptureResolution.from(prefs.getString(RESOLUTION, null)))

    /** Read in composition, so screens follow a change. Setting it saves it. */
    var courtTiming: CourtTiming
        get() = timingState.value
        set(value) {
            timingState.value = value
            prefs.edit().putString(COURT_TIMING, value.key).apply()
        }

    var resolution: CaptureResolution
        get() = resolutionState.value
        set(value) {
            resolutionState.value = value
            prefs.edit().putString(RESOLUTION, value.key).apply()
        }

    companion object {
        const val FILE = "settings"
        const val COURT_TIMING = "courtTiming"
        const val RESOLUTION = "resolution"
    }
}
