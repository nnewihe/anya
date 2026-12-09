// MainActivity.kt -- the one activity: landscape only (the back sensor's own
// orientation, so camera frames need no rotation and preview taps map straight
// to analysis pixels), screen kept on while recording, dark theme, no system bars.
package com.build2launch.anyatennis.app

import android.Manifest
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.snapshotFlow
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.build2launch.anya2.engine.Point2
import com.build2launch.anyatennis.BuildConfig
import com.build2launch.anyatennis.screens.AppTheme
import com.build2launch.anyatennis.screens.RootScreen
import java.io.File

class MainActivity : ComponentActivity() {
    private val model get() = AnyaTennisApp.model
    private var afterPermissions: (() -> Unit)? = null

    private val permissions = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        afterPermissions?.invoke()
        afterPermissions = null
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        hideSystemBars()
        setContent {
            AppTheme {
                LaunchedEffect(Unit) {
                    snapshotFlow { model.current?.isRecording == true }.collect { recording ->
                        if (recording) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                        else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    }
                }
                RootScreen(model, requestPermissions = ::withPermissions)
            }
        }
        if (savedInstanceState == null) handleReplay(intent)
    }

    /** No status or navigation bar, as the iOS app in landscape: a swipe from the edge shows them for a moment. */
    private fun hideSystemBars() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        WindowInsetsControllerCompat(window, window.decorView).apply {
            systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            hide(WindowInsetsCompat.Type.systemBars())
        }
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) hideSystemBars()
    }

    /** Ask for the camera (needed), microphone and notifications (optional), then run `then`. */
    private fun withPermissions(then: () -> Unit) {
        val wanted = buildList {
            add(Manifest.permission.CAMERA)
            add(Manifest.permission.RECORD_AUDIO)
            if (Build.VERSION.SDK_INT >= 33) add(Manifest.permission.POST_NOTIFICATIONS)
        }
        afterPermissions = then
        permissions.launch(wanted.toTypedArray())
    }

    override fun onStart() {
        super.onStart()
        model.foregrounded()
    }

    override fun onStop() {
        super.onStop()
        if (!isChangingConfigurations) model.backgrounded()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleReplay(intent)
    }

    /** DEBUG only: --es refinish <match id>, or --es replay <file> --es corners x1,y1,...,x4,y4 [--ef speed 1]. */
    private fun handleReplay(intent: Intent?) {
        if (!BuildConfig.DEBUG || intent == null) return
        intent.getStringExtra("refinish")?.let { id ->
            // Re-run Finish on a match: restores from its perception log (no pose) and cuts the reel again.
            runCatching { com.build2launch.anyatennis.storage.MatchStore.load(id) }.getOrNull()?.let { model.finish(it) }
            return
        }
        val path = intent.getStringExtra("replay") ?: return
        val numbers = intent.getStringExtra("corners")?.split(",")?.mapNotNull { it.trim().toDoubleOrNull() }
        if (numbers == null || numbers.size != 8) { model.error = "replay needs --es corners x1,y1,...,x4,y4"; return }
        val corners = List(4) { Point2(numbers[2 * it], numbers[2 * it + 1]) }
        model.replay(File(path), corners, intent.getFloatExtra("speed", 1f).toDouble())
    }
}
