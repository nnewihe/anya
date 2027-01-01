// AppModel.kt -- which screen is up, and the match it is about (AppModel in
// AnyaTennisApp.swift). One per process (AnyaTennisApp.model), so the camera
// and a recording outlive the activity being recreated or sent to the back.
//
// Screens, in the order a match goes through them:
//   home        what Anya Tennis is; Start a match / My matches / Settings
//   settings    when to mark the court, recording quality
//   list        My matches: past matches, "New match", matches to finish
//   setup       camera preview: aim at the whole court, then Start recording
//               (court before recording: Next, to calibrate)
//   calibrate   court before recording: tap the four corners on the live preview
//   record      recording, with live analysis status; Stop
//   paused      after the camera was taken or a writer failed: resume or finish
//   court       court after Stop: tap the four singles corners on a recorded frame
//   finish      the far player, camera track and reel; match info typed meanwhile
//   detail      the reel: play, save to the Gallery, share, YouTube
//
// And the account, from the account icon on home or from the gate before a reel:
//   signIn      Google, Apple or email; needed to make a reel
//   paywall     Premium: the plans, the trial, restore
//   account     plan, billing, a password for desktop, sign out, delete
//
// The gate (Premium): recording is never blocked, because a match can't be
// recorded again. A reel is made only after claimMatch() says yes (signed in,
// Premium or the free match of the last 60 days), or, offline, under an entitled
// user's grace. Otherwise the match waits in My matches (`waiting`).
package com.build2launch.anyatennis.app

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import com.build2launch.anya2.engine.Point2
import com.build2launch.anya2.perception.NoFeaturesInCalibrationFrame
import androidx.compose.runtime.snapshotFlow
import com.build2launch.anyatennis.account.AuthRepo
import com.build2launch.anyatennis.account.BillingRepo
import com.build2launch.anyatennis.account.EntitlementRepo
import com.build2launch.anyatennis.capture.CameraSession
import com.build2launch.anyatennis.capture.CaptureResolution
import com.build2launch.anyatennis.capture.FramePipeline
import com.build2launch.anyatennis.capture.FileReplay
import com.build2launch.anyatennis.storage.MatchManifest
import com.build2launch.anyatennis.storage.MatchStore
import com.build2launch.anyatennis.storage.RecordedFrames
import com.build2launch.anya2.perception.BgrImage
import kotlin.math.roundToInt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.MainScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import java.io.File
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.time.format.FormatStyle

class AppModel(private val context: Context) {
    sealed class Screen {
        data object Home : Screen()
        data object List : Screen()
        data object Settings : Screen()
        data object Setup : Screen()
        data object Calibrate : Screen()
        data object Court : Screen()
        data object Record : Screen()
        data object Paused : Screen()
        data object Finish : Screen()
        data class Detail(val id: String) : Screen()
        data object SignIn : Screen()
        data object Paywall : Screen()
        data object Account : Screen()
    }

    var screen by mutableStateOf<Screen>(Screen.Home)
        private set
    var matches by mutableStateOf<List<MatchManifest>>(emptyList())
        private set
    var current by mutableStateOf<MatchController?>(null)
        private set
    var error by mutableStateOf<String?>(null)
    /** The live pipeline (camera or replay), for the preview. */
    var pipeline by mutableStateOf<FramePipeline?>(null)
        private set

    val scope = MainScope()
    val settings = AppSettings(context)
    private val camera = CameraSession(context)
    private var choice: CameraSession.Choice? = null

    /** The sizes this phone's back camera records at 30 fps (asked once: no camera is opened). */
    val supportedResolutions: Set<CaptureResolution> by lazy { camera.supportedResolutions() }
    // ── the account ──
    val auth = AuthRepo(context)
    val entitlement = EntitlementRepo(context, auth)
    val billing = BillingRepo(context, auth, entitlement, scope)
    /** A short, non-blocking message over the screen (e.g. no free match left). */
    var notice by mutableStateOf<String?>(null)
    /** The match the sign-in or paywall screen was opened for; it carries on once that's sorted. */
    var pendingMatch by mutableStateOf<String?>(null)
        private set
    /** Where the account screens go back to. */
    private var returnTo: Screen = Screen.Home

    init {
        camera.onInterrupted = { why -> scope.launch { interrupted(why) } }
        // A purchase verified by the server: carry on the match that was waiting for it.
        scope.launch { snapshotFlow { billing.granted }.collect { if (it > 0) premiumGranted() } }
    }

    fun launch() = scope.launch {
        withContext(Dispatchers.IO) { MatchStore.all().forEach { MatchController.recoverIfInterrupted(it) } }
        refresh()
        refreshAccount()
    }

    /** Entitlement and any purchase the server hasn't seen yet (on launch and every resume). */
    private fun refreshAccount() = scope.launch {
        if (!auth.available || auth.uid == null) return@launch
        entitlement.refresh()
        runCatching { billing.restore() }.onFailure { Log.w(TAG, "billing restore failed", it) }
    }

    fun refresh() { matches = MatchStore.all() }

    // ── the camera ────────────────────────────────────────────────────────

    private val hasCamera get() = granted(Manifest.permission.CAMERA)
    private val hasMicrophone get() = granted(Manifest.permission.RECORD_AUDIO)
    private fun granted(permission: String) = ContextCompat.checkSelfPermission(context, permission) == PackageManager.PERMISSION_GRANTED

    /**
     * Open the camera into a pipeline at `wanted` (once; both stay open while a
     * match is on screen). A new match records at the Settings size, falling
     * back to the other one when the camera can't; a resumed match at its own.
     */
    private suspend fun openCamera(wanted: CaptureResolution = settings.resolution, fallBack: Boolean = true) {
        val resolution = if (!fallBack) wanted else CaptureResolution.pick(wanted, supportedResolutions) ?: wanted
        if (choice != null && choice?.resolution != resolution) {
            // Another size: the pipeline's buffers are sized for the old one.
            closeCamera()
            choice = null
        }
        if (camera.isOpen && pipeline != null) return
        val chosen = choice ?: camera.choose(resolution).also { choice = it }
        val made = pipeline ?: withContext(Dispatchers.IO) {
            FramePipeline(resolution.width, resolution.height, chosen.sensorFlipped, camera = true)
        }
        pipeline = made
        camera.open(chosen, made.inputSurface)
    }

    private fun closeCamera() {
        camera.close()
        pipeline?.close()
        pipeline = null
    }

    /** The activity went to the back: let the camera go unless a part is being recorded. */
    fun backgrounded() {
        if (current?.isRecording != true && (screen == Screen.Setup || screen == Screen.Calibrate || screen == Screen.Paused)) closeCamera()
    }

    /** The activity is back: reopen the camera for the screens that show it. */
    fun foregrounded() {
        if ((screen == Screen.Setup || screen == Screen.Calibrate) && !camera.isOpen) scope.launch { runCatching { openCamera() }.onFailure { fail(it) } }
        if (current?.isRecording != true) refreshAccount()
    }

    // ── moving between screens ────────────────────────────────────────────

    fun newMatch() = scope.launch {
        if (!hasCamera) { error = "Anya needs the camera to record the match. Allow it in Settings."; return@launch }
        try {
            openCamera()
            screen = Screen.Setup
        } catch (failure: Throwable) {
            fail(failure)
        }
    }

    /** Court before recording: from the setup screen to the corner taps on the live preview. */
    fun showCalibrate() { if (pipeline != null) screen = Screen.Calibrate }

    /** Back from the corner taps to framing the court. */
    fun backToSetup() { screen = Screen.Setup }

    /**
     * Start recording a new match: from the setup screen (court after Stop,
     * `corners` null), or from the calibrate screen with the four corners tapped
     * on the live preview (analysis px), whose frame becomes the court's reference.
     */
    fun startMatch(corners: List<Point2>? = null) = scope.launch {
        val pipeline = pipeline ?: return@launch
        try {
            val controller = withContext(Dispatchers.IO) {
                if (corners == null) {
                    MatchController.create(context, pipeline.sourceWidth, pipeline.sourceHeight, CameraSession.FPS.toDouble())
                } else {
                    val frame = pipeline.grabNear() ?: throw MatchController.SetupError("No picture from the camera yet.")
                    MatchController.create(corners, frame, context, pipeline.sourceWidth, pipeline.sourceHeight, CameraSession.FPS.toDouble())
                }
            }
            show(controller)
            record()
            if (controller.isRecording) noFreeMatchNotice()
            // Nothing recorded (e.g. low storage): don't leave an empty match behind.
            if (!controller.isRecording && controller.manifest.parts.isEmpty()) delete(controller.manifest.id)
        } catch (failure: Throwable) {
            fail(failure)
        }
    }

    private suspend fun record() {
        val current = current ?: return
        val pipeline = pipeline ?: return
        current.onRecordingFailed = { _ ->
            RecordingService.stop(context)
            screen = Screen.Paused
            refresh()
        }
        try {
            RecordingService.start(context)
            current.startRecording(pipeline, choice?.clockIsBoottime ?: false, hasMicrophone)
            screen = Screen.Record
        } catch (failure: Throwable) {
            RecordingService.stop(context)
            fail(failure)
            refresh()
            screen = Screen.List
        }
    }

    /** Resume recording an interrupted (paused or calibrated) match. */
    fun resume(manifest: MatchManifest) = scope.launch {
        if (current?.manifest?.id != manifest.id) show(MatchController(manifest, context))
        if (!hasCamera) { error = "Anya needs the camera to record the match. Allow it in Settings."; return@launch }
        try {
            // At the size it began with: its court and far band are in those pixels.
            openCamera(CaptureResolution.forSource(manifest.sourceWidth, manifest.sourceHeight), fallBack = false)
            record()
        } catch (failure: Throwable) {
            fail(failure)
        }
    }

    /** Stop recording: on to the court taps (or, if the court is already known, straight to finishing). */
    fun stop() = scope.launch {
        val current = current ?: return@launch
        RecordingService.finishing(context)
        try {
            current.stop()
        } finally {
            RecordingService.stop(context)
        }
        closeCamera()
        refresh()
        continueFinishing(current)
    }

    /** The notification's Stop: the same as the Stop button. */
    fun stopFromNotification() { if (current?.isRecording == true) stop() else RecordingService.stop(context) }

    /** Finish a paused, failed or court-waiting match without recording more. */
    fun finish(manifest: MatchManifest) = scope.launch {
        if (current?.manifest?.id != manifest.id) show(MatchController(manifest, context))
        closeCamera()
        val controller = current ?: return@launch
        if (manifest.state == MatchManifest.State.paused) {
            controller.update { it.copy(state = if (it.hasCourt) MatchManifest.State.finishing else MatchManifest.State.needsCourt) }
        }
        continueFinishing(controller)
    }

    /** The four corners were tapped on `frame` (pose sample `sample`). */
    fun setCourt(corners: List<Point2>, frame: BgrImage, sample: Int) = scope.launch {
        val controller = current ?: return@launch
        try {
            withContext(Dispatchers.IO) { controller.setCourt(corners, frame, sample) }
        } catch (failure: Throwable) {
            fail(failure)
            return@launch
        }
        continueFinishing(controller)
    }

    private suspend fun continueFinishing(controller: MatchController, gate: Boolean = true) {
        if (!controller.manifest.hasCourt) {
            screen = Screen.Court
            return
        }
        if (gate && controller.manifest.premium == null && !passGate(controller)) return
        screen = Screen.Finish
        RecordingService.finishing(context)
        try {
            controller.finish()
        } finally {
            RecordingService.stop(context)
        }
        refresh()
        // The tapped frame couldn't anchor the court: back to the taps.
        if (controller.manifest.state == MatchManifest.State.needsCourt && current === controller) screen = Screen.Court
    }

    // ── Premium: the gate before a reel ───────────────────────────────────

    /** claimMatch() for this match; false leaves it waiting in My matches (and opens what it waits for). */
    private suspend fun passGate(controller: MatchController): Boolean {
        val id = controller.manifest.id
        screen = Screen.Finish
        controller.finishingStep = "Checking your account…"
        val gate = entitlement.gate(id)
        controller.finishingStep = ""
        if (current !== controller) return false
        when (gate) {
            is EntitlementRepo.Gate.Proceed -> {
                controller.update { it.copy(premium = gate.kind, waiting = null) }
                if (pendingMatch == id) pendingMatch = null
                return true
            }
            EntitlementRepo.Gate.NeedsSignIn -> {
                wait(controller, "signIn", "Recorded. Sign in to make the reel.")
                openForMatch(id, Screen.SignIn)
            }
            EntitlementRepo.Gate.NeedsEmailVerification -> {
                wait(controller, "verify", "Confirm your email to make the reel: tap the link we sent you, then Make the reel.")
                openForMatch(id, Screen.Account)
            }
            is EntitlementRepo.Gate.Refused -> {
                val next = gate.nextFreeAt?.let { " Your next free match is ${day(it)}." } ?: ""
                wait(controller, "premium", "Waiting for Premium. Your match is saved.$next")
                openForMatch(id, Screen.Paywall)
            }
            EntitlementRepo.Gate.Offline -> {
                wait(controller, "network", "Connect to the internet to make this reel. Your match is saved.")
                screen = Screen.List
            }
            is EntitlementRepo.Gate.Failed -> {
                wait(controller, "network", "Couldn't check your account. Your match is saved; try again.")
                error = gate.message
                screen = Screen.List
            }
        }
        return false
    }

    private fun wait(controller: MatchController, why: String, message: String) {
        controller.update { it.copy(state = MatchManifest.State.failed, waiting = why, lastError = message) }
        refresh()
    }

    private fun openForMatch(id: String, destination: Screen) {
        pendingMatch = id
        returnTo = Screen.List
        screen = destination
        if (destination == Screen.Paywall) scope.launch { billing.loadPlans() }
    }

    /** startMatch(): a heads-up, never a block, when this reel will need Premium. */
    private fun noFreeMatchNotice() {
        val info = entitlement.info ?: return
        if (!auth.available || info.active || info.freeMatchAvailable) return
        val until = info.nextFreeAt?.let { " until ${day(it)}" } ?: ""
        notice = "No free match left$until. Keep recording: the match is saved, and Premium makes the reel."
    }

    fun showSignIn(forMatch: String? = null) = openAccountScreen(Screen.SignIn, forMatch)
    fun showPaywall(forMatch: String? = null) = openAccountScreen(Screen.Paywall, forMatch)
    fun showAccount() = openAccountScreen(Screen.Account, null)

    private fun openAccountScreen(destination: Screen, forMatch: String?) {
        if (screen != Screen.SignIn && screen != Screen.Paywall && screen != Screen.Account) returnTo = screen
        if (forMatch != null) { pendingMatch = forMatch; returnTo = Screen.List }
        if (destination == Screen.Paywall) scope.launch { billing.loadPlans() }
        screen = destination
    }

    /** Back from an account screen: where it was opened from. A waiting match stays waiting. */
    fun closeAccountScreen() {
        if (screen == Screen.SignIn && afterSignIn != null) { screen = afterSignIn!!; afterSignIn = null; return }
        pendingMatch = null
        refresh()
        screen = returnTo
    }

    /** Where sign-in goes on success when it was opened from another account screen. */
    private var afterSignIn: Screen? = null

    /** The paywall's Sign in: back to the paywall afterwards. */
    fun signInThenPaywall() {
        afterSignIn = Screen.Paywall
        screen = Screen.SignIn
    }

    /** Sign-in succeeded: carry on the waiting match, or go where sign-in was asked for. */
    fun signedIn() = scope.launch {
        val then = afterSignIn.also { afterSignIn = null }
        entitlement.refresh(forceToken = true)
        runCatching { billing.restore() }
        val id = pendingMatch
        when {
            id != null -> carryOn(id)
            then != null -> { screen = then; if (then == Screen.Paywall) billing.loadPlans() }
            else -> { refresh(); screen = if (returnTo == Screen.Home) Screen.Account else returnTo }
        }
    }

    private fun premiumGranted() {
        val id = pendingMatch ?: return
        scope.launch { carryOn(id) }
    }

    /** Finish a match that was waiting on the account, now that it may be ready. */
    private suspend fun carryOn(id: String) {
        pendingMatch = null
        val manifest = runCatching { MatchStore.load(id) }.getOrNull() ?: run { closeAccountScreen(); return }
        finish(manifest)
    }

    fun signOut() = scope.launch {
        auth.signOut()
        entitlement.clear()
        screen = Screen.Home
    }

    /** Deleting the account: kept here, not in a screen, so leaving Settings can't cancel it halfway. */
    sealed class Deletion {
        object Working : Deletion()
        /** `storeSubscription`: one must still be cancelled in the Play Store or App Store. */
        class Done(val storeSubscription: Boolean) : Deletion()
        class Failed(val why: String) : Deletion()
    }

    var deletion by mutableStateOf<Deletion?>(null)
        private set

    fun deleteAccount() {
        if (deletion == Deletion.Working) return
        deletion = Deletion.Working
        scope.launch {
            deletion = try {
                val store = entitlement.deleteAccount()
                auth.signOut()
                if (screen == Screen.Settings || screen == Screen.Account) screen = Screen.Home
                Deletion.Done(store)
            } catch (e: Throwable) {
                Log.w("AnyaAccount", "deleteAccount failed", e)
                Deletion.Failed("Check your connection and try again.")
            }
        }
    }

    fun deletionSeen() { deletion = null }

    private fun day(unixSeconds: Long): String =
        DateTimeFormatter.ofLocalizedDate(FormatStyle.MEDIUM).withZone(ZoneId.systemDefault()).format(Instant.ofEpochSecond(unixSeconds))

    fun showDetail(id: String) {
        if (current?.manifest?.id != id) {
            val manifest = runCatching { MatchStore.load(id) }.getOrNull() ?: return
            show(MatchController(manifest, context))
        }
        screen = Screen.Detail(id)
    }

    /** The home page: what the app is, and the way in. */
    fun showHome() = leave(Screen.Home)

    /** My matches. */
    fun showMatches() = leave(Screen.List)

    /** Settings: when to mark the court, recording quality. */
    fun showSettings() {
        if (deletion is Deletion.Failed) deletion = null   // an old failure, already read
        leave(Screen.Settings)
    }

    private fun leave(destination: Screen) {
        if (current?.isRecording != true) {
            current?.close()
            current = null
            closeCamera()
        }
        refresh()
        screen = destination
    }

    fun delete(id: String) {
        if (current?.manifest?.id == id) { current?.close(); current = null }
        runCatching { MatchStore.delete(id) }
        refresh()
    }

    private fun show(controller: MatchController) {
        if (current !== controller) current?.close()
        current = controller
    }

    private suspend fun interrupted(why: String) {
        // Only while recording: during Stop the part is already ending.
        val current = current ?: return
        if (!current.isRecording || screen != Screen.Record) { closeCamera(); return }
        current.pauseRecording()
        RecordingService.stop(context)
        closeCamera()
        current.error = "Recording paused: $why. What was recorded before is safe."
        screen = Screen.Paused
        refresh()
    }

    private fun fail(failure: Throwable) {
        Log.w(TAG, "failed", failure)
        error = when (failure) {
            // The camera tracker needs court texture to lock onto (a blank wall or a covered lens has none).
            is NoFeaturesInCalibrationFrame ->
                "The camera can't see enough of the court. Point it at the whole court, check the lens is clean, then start a new match."
            else -> failure.message ?: failure.toString()
        }
    }

    // ── debug: a whole match from a file, through the real recording path ──

    /**
     * `adb shell am start -n com.build2launch.anyatennis/.app.MainActivity --es replay /path.mp4 --es corners x1,y1,...,x4,y4 [--ef speed 1]`
     * Follows the Settings court timing: before recording, the corners go on the
     * file's first frame at create time (everything analysed live); after, on the
     * recorded frame nearest 10 s once the replay stops.
     */
    fun replay(file: File, corners: List<Point2>, speed: Double) = scope.launch {
        val courtFirst = settings.courtTiming == CourtTiming.BEFORE
        try {
            val format = withContext(Dispatchers.IO) { FileReplay.format(file) }
            closeCamera()
            RecordingService.finishing(context)   // keep the process running if the app leaves the screen
            val made = withContext(Dispatchers.IO) { FramePipeline(format.width, format.height, flip = false) }
            pipeline = made
            Log.i(TAG, "[replay] ${file.name} ${format.width}x${format.height} @ ${format.fps} at ${speed}x")
            withContext(Dispatchers.IO) {
                FileReplay.play(file, made, speed) { firstFrame ->
                    runBlocking(Dispatchers.Main) {
                        val controller = withContext(Dispatchers.IO) {
                            if (courtFirst) MatchController.create(corners, firstFrame, context, format.width, format.height, format.fps)
                            else MatchController.create(context, format.width, format.height, format.fps)
                        }
                        Log.i(TAG, "[replay] court ${if (courtFirst) "before recording (live)" else "after Stop"}")
                        show(controller)
                        controller.startRecording(made, cameraClockIsBoottime = false, withAudio = false)
                        screen = Screen.Record
                    }
                }
            }
            Log.i(TAG, "[replay] file done; stopping")
            val controller = current ?: return@launch
            val stopped = System.nanoTime()
            try { controller.stop() } finally { RecordingService.stop(context) }
            closeCamera()
            refresh()
            if (courtFirst) {
                continueFinishing(controller)
                val m = controller.manifest
                Log.i(TAG, "[replay] state ${m.state}; reel ${m.reel}; error ${m.lastError ?: "none"}; " +
                    "%.1f s from Stop to the reel".format((System.nanoTime() - stopped) / 1e9))
                return@launch
            }
            // The court, as a user would tap it after Stop: the replay's corners on the
            // recorded frame nearest 10 s (camera.reference_index picks frame 300).
            val wanted = (10 * format.fps).roundToInt()
            val tapped = withContext(Dispatchers.IO) { RecordedFrames.frame(controller.manifest, wanted) }
            if (tapped == null) { Log.e(TAG, "[replay] no recorded frame to tap the court on"); return@launch }
            Log.i(TAG, "[replay] court on sample ${tapped.first}")
            withContext(Dispatchers.IO) { controller.setCourt(corners, tapped.second, tapped.first) }
            continueFinishing(controller, gate = false)   // debug only: no account needed
            val m = controller.manifest
            Log.i(TAG, "[replay] state ${m.state}; reel ${m.reel}; error ${m.lastError ?: "none"}")
        } catch (failure: Throwable) {
            Log.e(TAG, "[replay] failed", failure)
            fail(failure)
        }
    }

    companion object { private const val TAG = "AnyaApp" }
}
