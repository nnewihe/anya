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
//
// Account (sheets over any screen): SignInView, PaywallView, AccountView.
// Recording is never gated; making the reel is (continueFinishing): it needs
// a signed-in account and either Premium or the free match (one per rolling
// 60 days, counted by the server's claimMatch). A refused match waits in My
// matches as "Waiting for Premium" until it may be made.
import AVFoundation
import Combine
import SwiftUI
#if canImport(GoogleSignIn)
import GoogleSignIn
#endif

@main
struct AnyaTennisApp: App {
    @UIApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @StateObject private var model: AppModel

    init() {
        AccountConfig.configure()        // Firebase, before anything touches Auth
        _model = StateObject(wrappedValue: AppModel())
    }

    var body: some Scene {
        WindowGroup {
            RootView()
                .environmentObject(model)
                .environmentObject(model.auth)
                .environmentObject(model.entitlements)
                .environmentObject(model.store)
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

    // ── account ───────────────────────────────────────────────────────────

    enum AccountSheet: Identifiable, Equatable {
        case signIn
        case paywall(String?)
        case account
        case deleteAccount
        var id: String {
            switch self {
            case .signIn: "signIn"
            case .paywall: "paywall"
            case .account: "account"
            case .deleteAccount: "deleteAccount"
            }
        }
    }

    @Published var sheet: AccountSheet?
    /// A short note over any screen (hides itself).
    @Published var banner: String?
    /// The reel gate is asking the server.
    @Published private(set) var checkingReel = false
    let auth: AuthService
    let entitlements: EntitlementService
    let store = Store()
    /// The match whose reel waits on the sign-in or purchase now on screen.
    private var pendingReel: String?
    private var accountChanges: AnyCancellable?
    #if DEBUG
    private var bypassReelGate = false
    #endif

    init() {
        auth = AuthService()
        let backend: AccountBackend
        #if DEBUG
        backend = AccountConfig.usesStub ? StubBackend.shared : FirebaseBackend()
        #else
        backend = FirebaseBackend()
        #endif
        entitlements = EntitlementService(backend: backend, auth: auth)
    }

    func launch() async {
        startAccount()
        YouTubeUploader.shared.reconnect()
        YouTubeUploader.shared.onFinished = { [weak self] matchID, videoID, error in
            self?.uploadFinished(matchID: matchID, videoID: videoID, error: error)
        }
        var all = MatchStore.all()
        for i in all.indices { await MatchController.recoverIfInterrupted(&all[i]) }
        matches = MatchStore.all()
        #if DEBUG
        // The replay harness makes reels with no account.
        bypassReelGate = ReplayRequest.fromLaunchArguments() != nil
            || UserDefaults.standard.bool(forKey: "AnyaFinishFailed")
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
            if controller.isRecording { showStartBanner() }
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
        if manifest.state == .paused || manifest.state == .awaitingPremium {
            current?.update { $0.state = $0.hasCourt ? .finishing : .needsCourt }
        }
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
        guard await mayMakeReel(controller) else { return }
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

    // ── the reel gate and the account ─────────────────────────────────────

    /// Sign-in, then claimMatch (Premium, or the free match). Refused: the
    /// match waits in My matches, and the sign-in or paywall opens.
    private func mayMakeReel(_ controller: MatchController) async -> Bool {
        #if DEBUG
        if bypassReelGate { return true }
        #endif
        if controller.manifest.reelAllowedAt != nil { return true }
        checkingReel = true
        let gate = await entitlements.authorizeReel(matchID: controller.manifest.id)
        checkingReel = false
        let id = controller.manifest.id
        switch gate {
        case .allowed:
            controller.update { $0.reelAllowedAt = Date() }
            return true
        case .signIn:
            wait(controller, "Sign in to make this reel. The match is saved.")
            pendingReel = id
            sheet = .signIn
        case .premium(let next):
            let when = next.map { " Your next free match is \($0.formatted(date: .abbreviated, time: .omitted))." } ?? ""
            wait(controller, "Waiting for Premium. The match is saved." + when)
            pendingReel = id
            sheet = .paywall("Your match is saved. Start Premium to get the reel.")
        case .offline:
            wait(controller, "Connect to the internet to make this reel. The match is saved.")
            banner = "Connect to the internet to make this reel. It's saved in My matches."
        case .failed(let message):
            wait(controller, message)
            error = message
        }
        return false
    }

    private func wait(_ controller: MatchController, _ message: String) {
        controller.update {
            $0.state = .awaitingPremium
            $0.lastError = message
        }
        refresh()
        screen = .list
    }

    private func startAccount() {
        store.canDeliver = { [weak self] in self?.auth.user != nil }
        store.deliver = { [weak self] jws in
            guard let self else { return }
            try await self.entitlements.backend.verifyAppleTransaction(jws: jws)
            await self.entitlements.refresh()
        }
        store.start()
        accountChanges = auth.$user.map(\.?.uid).removeDuplicates().sink { [weak self] uid in
            Task { @MainActor in
                guard let self else { return }
                guard uid != nil else { self.entitlements.signedOut(); return }
                await self.entitlements.refresh()
                // Subscriptions this Apple ID already holds (reinstall, new phone).
                try? await self.store.sendCurrentEntitlements()
            }
        }
    }

    /// From the start of a match: a reminder, never a block.
    private func showStartBanner() {
        if !auth.isSignedIn {
            banner = "Recording. Sign in after the match to make the reel."
        } else if entitlements.noFreeMatchLeft {
            let next = entitlements.info?.nextFreeAt.map { " until \($0.formatted(.dateTime.month(.abbreviated).day()))" } ?? ""
            banner = "Recording. No free match left\(next): the recording is saved, and its reel needs Premium."
        }
    }

    /// A sign-in finished (SignInView).
    func signedIn() async {
        await entitlements.refresh()
        if pendingReel != nil || sheet == .signIn { sheet = nil }
        await resumePendingReel()
    }

    /// Premium bought, restored, or already there (PaywallView).
    func purchased() async {
        sheet = nil
        await entitlements.refresh()
        if entitlements.isPremium { banner = "Welcome to Anya Premium." }
        await resumePendingReel()
    }

    /// The sheet went away: forget the waiting reel unless another sheet took over.
    func sheetDismissed() {
        if sheet == nil { pendingReel = nil }
    }

    private func resumePendingReel() async {
        guard let id = pendingReel else { return }
        pendingReel = nil
        guard current?.isRecording != true, let manifest = try? MatchStore.load(id),
              manifest.state == .awaitingPremium else { return }
        await finish(manifest)
    }

    func signOut() {
        auth.signOut()
        entitlements.signedOut()
        sheet = nil
    }

    func deleteAccount() async throws {
        try await auth.revokeAppleIfNeeded()
        let storeSubscription = try await entitlements.backend.deleteAccount()
        auth.signOut()
        entitlements.signedOut()
        sheet = nil
        switch storeSubscription {
        case .apple:
            banner = "Your account is deleted. Your App Store subscription is still active: cancel it in Settings › your name › Subscriptions."
        case .google:
            banner = "Your account is deleted. Cancel your Google Play subscription in the Play Store so it doesn't renew."
        default:
            banner = "Your account is deleted."
        }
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
