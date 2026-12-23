// AnyaTennisApp.swift
//
// Record a tennis match; get the highlight reel seconds after Stop.
//
// Screens, in the order a match goes through them:
//   HomeView          what Anya Tennis is, how it works; New match / My matches;
//                     the gear opens SettingsView
//   SettingsView      court before or after recording; 4K or 1080p
//   MatchListView     past matches, "New match", interrupted matches
//   SetupView         camera preview; frame the court (court after Stop)
//   CalibrateView     camera preview; tap the four singles corners (court before)
//   RecordView        recording, with live analysis status; Stop
//   CourtTapView      after Stop (court after): tap the corners on a recorded frame
//   (PausedView)      after a phone call / backgrounding: resume or finish
//   FinishView        analysis catches up and the reel is cut; match info
//                     is typed here meanwhile
//   MatchDetailView   the reel: play, save to Photos, share, YouTube
import AVFoundation
import Combine
import SwiftUI
#if canImport(GoogleSignIn)
import GoogleSignIn
#endif

@main
struct AnyaTennisApp: App {
    @UIApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @StateObject private var model = AppModel()

    var body: some Scene {
        WindowGroup {
            RootView()
                .environmentObject(model)
                .preferredColorScheme(.dark)
                #if canImport(GoogleSignIn)
                .onOpenURL { GIDSignIn.sharedInstance.handle($0) }
                #endif
                .task { await model.launch() }
        }
    }
}

final class AppDelegate: NSObject, UIApplicationDelegate {
    /// Landscape-right only: the camera sensor's own orientation (CameraSession).
    func application(_ application: UIApplication,
                     supportedInterfaceOrientationsFor window: UIWindow?) -> UIInterfaceOrientationMask {
        .landscapeRight
    }

    func application(_ application: UIApplication, handleEventsForBackgroundURLSession identifier: String,
                     completionHandler: @escaping () -> Void) {
        YouTubeUploader.shared.backgroundCompletion = completionHandler
        YouTubeUploader.shared.reconnect()
    }
}

/// Which screen is up, and the match it is about.
///
/// ObservableObject rather than @Observable: Observation needs iOS 17 and the
/// app supports iOS 16 (iPhone X). The current match's changes are forwarded
/// as this model's, so views reading `model.current?.…` still update.
@MainActor
final class AppModel: ObservableObject {
    enum Screen: Equatable {
        case home
        case settings
        case list
        case setup            // aim the camera, then Start recording
        case record
        case court            // after Stop: tap the four corners on a recorded frame
        case paused
        case finish
        case detail(String)
    }

    @Published var screen: Screen = .home
    @Published var matches: [MatchManifest] = []
    @Published var current: MatchController? {
        didSet {
            guard current !== oldValue else { return }
            currentChanges = current?.objectWillChange.sink { [weak self] _ in self?.objectWillChange.send() }
        }
    }
    @Published var error: String?
    private var currentChanges: AnyCancellable?
    let camera = CameraSession()
    let settings = AppSettings()

    func launch() async {
        YouTubeUploader.shared.reconnect()
        YouTubeUploader.shared.onFinished = { [weak self] matchID, videoID, error in
            self?.uploadFinished(matchID: matchID, videoID: videoID, error: error)
        }
        var all = MatchStore.all()
        for i in all.indices { await MatchController.recoverIfInterrupted(&all[i]) }
        matches = MatchStore.all()
        #if DEBUG
        if let replay = ReplayRequest.fromLaunchArguments() { await runReplay(replay) }
        if UserDefaults.standard.bool(forKey: "AnyaFinishFailed") {
            for match in matches where match.state == .failed || match.state == .paused {
                print("[replay] finishing \(match.id) (\(match.state.rawValue))")
                await finish(match)
                print("[replay] state \(current?.manifest.state.rawValue ?? "?"); reel \(String(describing: current?.manifest.reel)); "
                      + "error \(current?.manifest.lastError ?? "none")")
            }
        }
        #endif
        NotificationCenter.default.addObserver(forName: AVCaptureSession.wasInterruptedNotification,
                                               object: camera.session, queue: .main) { [weak self] _ in
            Task { @MainActor in await self?.interrupted() }
        }
        NotificationCenter.default.addObserver(forName: AVCaptureSession.runtimeErrorNotification,
                                               object: camera.session, queue: .main) { [weak self] _ in
            Task { @MainActor in await self?.interrupted() }
        }
    }

    func refresh() { matches = MatchStore.all() }

    // ── moving between screens ────────────────────────────────────────────

    func newMatch() async {
        guard await CameraSession.requestPermissions() else {
            error = CameraSession.SetupError.cameraPermission.localizedDescription
            return
        }
        do {
            try configureCamera()
            camera.start()
            screen = .setup
        } catch {
            self.error = error.localizedDescription
        }
    }

    /// The camera at the resolution Settings asks for, or the other one if
    /// this phone can't record it.
    private func configureCamera() throws {
        let supported = CameraSession.supported()
        let wanted = settings.resolution
        try camera.configure(resolution: supported.contains(wanted) || supported.isEmpty ? wanted : supported[0])
    }

    /// Start recording a new match (from the setup or calibrate screen).
    /// `court`: the corners tapped on the live preview, and that frame.
    func startMatch(court: (corners: [CGPoint], frame: CVPixelBuffer)? = nil) async {
        do {
            let controller = try MatchController.create(camera: camera, sourceWidth: camera.resolution.width,
                                                        sourceHeight: camera.resolution.height, court: court)
            current = controller
            await record()
            // Nothing recorded (e.g. low storage): don't leave an empty match behind.
            if !controller.isRecording && controller.manifest.parts.isEmpty { delete(controller.manifest.id) }
        } catch {
            self.error = error.localizedDescription
        }
    }

    func record() async {
        guard let current else { return }
        current.onRecordingFailed = { [weak self] _ in
            self?.screen = .paused
            self?.refresh()
        }
        do {
            try await current.startRecording()
            screen = .record
        } catch {
            self.error = error.localizedDescription
            refresh()
            screen = .list
        }
    }

    /// Resume recording an interrupted (paused) match.
    func resume(_ manifest: MatchManifest) async {
        if current?.manifest.id != manifest.id { current = MatchController(manifest: manifest, camera: camera) }
        guard await CameraSession.requestPermissions() else { return }
        do {
            // The match's own resolution, whatever Settings says now.
            try camera.configure(resolution: CaptureResolution.of(width: manifest.sourceWidth))
            camera.start()
            await record()
        } catch {
            self.error = error.localizedDescription
        }
    }

    /// Stop recording: on to the court taps (or, if the court is already
    /// known, straight to finishing).
    func stop() async {
        guard let current else { return }
        await current.stop()
        camera.stop()
        refresh()
        await continueFinishing(current)
    }

    /// Finish a paused, failed or court-waiting match without recording more.
    func finish(_ manifest: MatchManifest) async {
        if current?.manifest.id != manifest.id { current = MatchController(manifest: manifest, camera: camera) }
        if manifest.state == .paused { current?.update { $0.state = $0.hasCourt ? .finishing : .needsCourt } }
        guard let current else { return }
        await continueFinishing(current)
    }

    /// The four corners were tapped on `frame` (pose sample `sample`).
    func setCourt(corners: [CGPoint], frame: CVPixelBuffer, sample: Int) async {
        guard let current else { return }
        do {
            try current.setCourt(corners: corners, frame: frame, sample: sample)
        } catch {
            self.error = error.localizedDescription
            return
        }
        await continueFinishing(current)
    }

    private func continueFinishing(_ controller: MatchController) async {
        guard controller.manifest.hasCourt else {
            screen = .court
            return
        }
        screen = .finish
        await controller.finish()
        refresh()
        // The tapped frame couldn't anchor the court: back to the taps.
        if controller.manifest.state == .needsCourt, self.current === controller { screen = .court }
    }

    func showDetail(_ id: String) {
        if current?.manifest.id != id, let manifest = try? MatchStore.load(id) {
            current = MatchController(manifest: manifest, camera: camera)
        }
        screen = .detail(id)
    }

    /// The home page: what the app is, and the way in.
    func showHome() { leave(to: .home) }

    /// Settings: court before or after recording, and the resolution.
    func showSettings() { leave(to: .settings) }

    /// The match list.
    func showMatches() { leave(to: .list) }

    private func leave(to destination: Screen) {
        if current?.isRecording != true { current = nil; camera.stop() }
        refresh()
        screen = destination
    }

    func delete(_ id: String) {
        try? MatchStore.delete(id)
        refresh()
    }

    #if DEBUG
    /// A whole match from a file, through the real recording path (FileReplay).
    /// The court as Settings says: before recording (on the file's frame at
    /// 10 s, as the live preview would give it) or after Stop.
    private func runReplay(_ replay: ReplayRequest) async {
        do {
            let format = try await FileReplay.format(of: replay.url)
            var court: (corners: [CGPoint], frame: CVPixelBuffer)?
            if settings.courtTiming == .before {
                guard let near = FrameScaler().near(try await FileReplay.calibrationFrame(of: replay.url)) else {
                    print("[replay] could not scale the calibration frame"); return
                }
                court = (replay.corners, near)
            }
            let controller = try MatchController.create(camera: camera, sourceWidth: format.width,
                                                        sourceHeight: format.height, sourceFPS: format.fps, court: court)
            current = controller
            try await controller.startRecording()
            screen = .record
            print("[replay] recording \(replay.url.lastPathComponent) at \(replay.speed)x")
            try await FileReplay.play(replay.url, into: camera, speed: replay.speed)
            print("[replay] file done; stopping")
            await controller.stop()
            camera.stop()
            if controller.manifest.hasCourt {
                print("[replay] court known before recording; finishing")
                let began = Date()
                await continueFinishing(controller)
                print("[replay] finished \(String(format: "%.1f", Date().timeIntervalSince(began))) s after Stop")
                print("[replay] state \(controller.manifest.state.rawValue); reel \(String(describing: controller.manifest.reel)); "
                      + "error \(controller.manifest.lastError ?? "none")")
                return
            }
            // The court, as a user would tap it after Stop: the replay's corners
            // on the recorded frame nearest 10 s (camera.reference_index picks frame 300).
            let wanted = Int((10 * format.fps).rounded())
            guard let tapped = try await RecordedFrames.frame(of: controller.manifest, near: wanted) else {
                print("[replay] no recorded frame to tap the court on"); return
            }
            print("[replay] court on sample \(tapped.sample)")
            await setCourt(corners: replay.corners, frame: tapped.pixels, sample: tapped.sample)
            print("[replay] state \(controller.manifest.state.rawValue); reel \(String(describing: controller.manifest.reel)); "
                  + "error \(controller.manifest.lastError ?? "none")")
        } catch {
            print("[replay] failed: \(error)")
            self.error = error.localizedDescription
        }
    }
    #endif

    private func interrupted() async {
        // Only while recording: during Stop the part is already ending.
        guard let current, current.isRecording, screen == .record else { return }
        await current.pauseRecording()
        screen = .paused
        refresh()
    }

    private func uploadFinished(matchID: String, videoID: String?, error: Error?) {
        guard var manifest = try? MatchStore.load(matchID) else { return }
        manifest.upload.videoID = videoID
        if videoID != nil { manifest.upload.sessionURL = nil }
        manifest.lastError = error?.localizedDescription
        if current?.manifest.id == matchID { current?.update { $0 = manifest } } else { try? MatchStore.save(manifest) }
        refresh()
    }
}
