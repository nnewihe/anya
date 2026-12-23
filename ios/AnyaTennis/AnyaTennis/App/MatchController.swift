// MatchController.swift
//
// One match from the first frame to the reel. Owns the recorders and the
// analysis while the match is open, keeps the manifest saved at every step,
// and publishes what the screens show.
//
//   create()             a new match: with the court (tapped on the live
//                        preview, Settings "before recording") or without
//   startRecording()     begin a part (the first, or after an interruption);
//                        the near pose pass runs live (AnalysisScheduler), and
//                        with the court known, the far pass and camera too
//   pauseRecording()     end the part (phone call, app backgrounded, kill)
//   stop()               end the part; the match then needs its court, or
//                        (court known) goes straight on to finish()
//   setCourt(...)        the four corners, tapped on a recorded frame
//   finish()             whatever the far pass + camera track still need
//                        (CourtFinisher), the reel
//
// The camera thread only touches the recorders; manifest changes funnel
// through the main actor.
import Anya2Engine
import Anya2Perception
import AVFoundation
import Combine
import UIKit

@MainActor
final class MatchController: ObservableObject {
    @Published private(set) var manifest: MatchManifest
    @Published private(set) var analysisStatus = AnalysisScheduler.Status()
    @Published private(set) var recordingSince: Date?
    @Published private(set) var finishingStep = ""
    @Published private(set) var finishProgress: CourtFinisher.Progress?
    @Published private(set) var error: String?

    let camera: CameraSession
    private var scheduler: AnalysisScheduler?
    private var master: MasterRecorder?
    private var proxies: ProxyRecorder?
    private let frameCounter = FrameCounter()
    private var endingPart = false
    private var schedulerOpening: Task<AnalysisScheduler, Error>?

    init(manifest: MatchManifest, camera: CameraSession) {
        self.manifest = manifest
        self.camera = camera
    }

    var isRecording: Bool { recordingSince != nil }

    /// Seconds recorded across all parts (the live part included).
    var secondsRecorded: Double {
        let finished = Double(manifest.parts.dropLast().reduce(0) { $0 + $1.frameCount }) / manifest.sourceFPS
        guard let last = manifest.parts.last else { return 0 }
        if let recordingSince { return finished + Date().timeIntervalSince(recordingSince) }
        return finished + Double(last.frameCount) / manifest.sourceFPS
    }

    // ── a new match ───────────────────────────────────────────────────────

    /// A new match, recorded at `sourceWidth` x `sourceHeight`. `court`: the
    /// corners tapped on the live preview before recording, and that preview
    /// frame (960x540 BGRA) -- the match is then analysed live. Without it the
    /// court is tapped after Stop, on a recorded frame.
    static func create(camera: CameraSession, sourceWidth: Int, sourceHeight: Int,
                       sourceFPS: Double = CameraSession.fps,
                       court: (corners: [CGPoint], frame: CVPixelBuffer)? = nil) throws -> MatchController {
        let manifest = MatchManifest(
            id: UUID().uuidString, createdAt: Date(), state: .paused,
            sourceWidth: sourceWidth, sourceHeight: sourceHeight, sourceFPS: sourceFPS,
            courtCorners: nil, band: nil)
        try MatchStore.create(manifest)
        let controller = MatchController(manifest: manifest, camera: camera)
        if let court {
            do {
                try controller.applyCourt(corners: court.corners, frame: court.frame, sample: 0)
                // The frame must anchor the camera track; better to know now than at Stop.
                let calibration = try CalibrationFrame.load(matchID: manifest.id)
                _ = try calibration.withGray {
                    try CameraReference(calibrationFrame: $0, courtCorners: court.corners.map { (x: Double($0.x), y: Double($0.y)) })
                }
            } catch {
                try? MatchStore.delete(manifest.id)
                if case CameraError.noFeaturesInCalibrationFrame = error { throw SetupError.unusablePreview }
                throw error
            }
            controller.manifest.liveCourt = true
            controller.save()
        }
        return controller
    }

    /// The four corners (analysis px: near-left, near-right, far-right,
    /// far-left), tapped on `frame` -- the 960x540 BGRA analysis frame of
    /// pose sample `sample`, decoded from the near proxy. It becomes the
    /// camera track's reference, so it must be a frame of this recording.
    func setCourt(corners: [CGPoint], frame: CVPixelBuffer, sample: Int) throws {
        try applyCourt(corners: corners, frame: frame, sample: sample)
        // Re-tapped after Stop: whatever ran live is redone from the master.
        manifest.liveCourt = false
        scheduler = nil
        schedulerOpening = nil
        manifest.state = .finishing
        manifest.lastError = nil
        save()
    }

    /// The court from four corners on `frame`: the far band, the calibration
    /// frame, and a fresh finish.log.
    private func applyCourt(corners: [CGPoint], frame: CVPixelBuffer, sample: Int) throws {
        let points = corners.map { (x: Double($0.x), y: Double($0.y)) }
        let band = FarBand(imageToCourt: Homography(courtCorners: points),
                           sourceWidth: manifest.sourceWidth, sourceHeight: manifest.sourceHeight)
        guard band.width > 32, band.height > 32 else { throw SetupError.farBaselineOffScreen }
        try CalibrationFrame.save(frame, matchID: manifest.id)
        CourtFinisher.reset(matchID: manifest.id)
        manifest.courtCorners = points.map { .init(x: $0.x, y: $0.y) }
        manifest.band = .init(x1: band.x1, y1: band.y1, x2: band.x2, y2: band.y2)
        manifest.calibrationSample = sample
    }

    /// What the master is recorded at.
    var resolution: CaptureResolution { .of(width: manifest.sourceWidth) }

    enum SetupError: LocalizedError {
        case farBaselineOffScreen, unusableFrame, unusablePreview, lowStorage(Int), recordingFailed(String)
        var errorDescription: String? {
            switch self {
            case .farBaselineOffScreen: "Those corners put the far baseline outside the picture. Check the far corners and try again."
            case .unusableFrame: "That frame can't anchor the court (too dark or blurred). Pick another frame and tap the corners again."
            case .unusablePreview: "The camera picture can't anchor the court (too dark or blurred). Check the view and tap the corners again."
            case .lowStorage(let perHour): "Less than 10 GB free. A match needs about \(perHour) GB an hour."
            case .recordingFailed(let why): "Recording stopped: \(why). What was recorded before is safe."
            }
        }
    }

    // ── recording ─────────────────────────────────────────────────────────

    func startRecording() async throws {
        guard !isRecording, !endingPart else { return }
        #if !targetEnvironment(simulator)
        guard MatchStore.freeBytes() > 10_000_000_000 else { throw SetupError.lowStorage(resolution.gigabytesPerHour) }
        #endif
        _ = try await analysisScheduler()   // restores from the log before new segments arrive
        let stride = PerceiveRules.stride(sourceFPS: manifest.sourceFPS).stride
        let cameraStep = CameraRules.sampleStep(sourceFPS: manifest.sourceFPS)
        let firstFrame = Self.nextPartStart(after: manifest.parts, grid: cameraStep * stride / gcd(cameraStep, stride))
        let file = String(format: "part-%03d.mov", manifest.parts.count + 1)
        let master = try MasterRecorder(url: MatchStore.file(file, of: manifest.id), width: manifest.sourceWidth,
                                        height: manifest.sourceHeight, bitRate: resolution.masterBitRate,
                                        withAudio: AVCaptureDevice.authorizationStatus(for: .audio) == .authorized)
        // Court known up front: the far band is cut live too, for the live far pass.
        var farRegion: FrameScaler.Region?
        if manifest.liveCourt == true, let band = CourtFinisher.farBand(of: manifest) {
            let crop = FarPass.alignedCrop(of: band).region
            farRegion = .init(x: crop.x, y: crop.y, width: crop.width, height: crop.height)
        }
        let proxies = ProxyRecorder(folder: MatchStore.folder(manifest.id), scaler: FrameScaler(farRegion: farRegion),
                                    sourceFPS: manifest.sourceFPS, poseStride: stride, firstSourceFrame: firstFrame,
                                    firstSegmentIndex: (manifest.segments.map(\.index).max() ?? 0) + 1)
        proxies.onSegment = { [weak self] segment in await self?.segmentFinished(segment) }
        self.master = master
        self.proxies = proxies
        manifest.parts.append(.init(file: file, firstSourceFrame: firstFrame, frameCount: 0, startedAt: Date()))
        manifest.state = .recording
        save()
        UIApplication.shared.isIdleTimerDisabled = true
        recordingSince = Date()

        let counter = frameCounter
        counter.set(-1)
        var reported = false
        camera.setHandlers(video: { [weak self] sample in
            let frame = proxies.sourceFrame(of: sample)
            master.append(video: sample)
            proxies.append(sample, sourceFrame: frame)
            counter.set(frame - firstFrame)
            // Watchdog: a failed writer or a nearly full disk ends the part
            // (with a message) instead of recording nothing while the clock runs.
            guard !reported, frame % 30 == 0 else { return }
            let problem: String? = !master.isHealthy || !proxies.isHealthy
                ? (master.error?.localizedDescription ?? "the video writer failed")
                : MatchStore.freeBytes() < 1_500_000_000 ? "the phone is out of storage" : nil
            if let problem {
                reported = true
                Task { @MainActor in await self?.recordingFailed(problem) }
            }
        }, audio: { sample in master.append(audio: sample) })
    }

    /// Called by the watchdog: the part so far is kept, the match pauses.
    var onRecordingFailed: ((String) -> Void)?

    private func recordingFailed(_ why: String) async {
        await pauseRecording()
        error = SetupError.recordingFailed(why).localizedDescription
        onRecordingFailed?(why)
    }

    /// End the current part. The match stays open: recording can resume.
    func pauseRecording() async {
        let background = UIApplication.shared.beginBackgroundTask(withName: "pause recording")
        defer { UIApplication.shared.endBackgroundTask(background) }
        await endPart()
        if manifest.state == .recording { manifest.state = .paused }
        save()
    }

    /// Stop for good. A match whose court is known goes straight on to
    /// `finish()`; otherwise it waits for the corners (`.needsCourt`).
    func stop() async {
        let background = UIApplication.shared.beginBackgroundTask(withName: "stop match")
        defer { UIApplication.shared.endBackgroundTask(background) }
        await endPart()
        manifest.state = manifest.hasCourt ? .finishing : .needsCourt
        save()
        // The near pass catches up meanwhile, so finishing has less to do.
        if let scheduler = try? await analysisScheduler() { Task { await scheduler.drain() } }
    }

    /// Everything that needs the court, then the reel (also resumes a
    /// finish the app was closed during, or retries a failed one).
    func finish() async {
        guard manifest.hasCourt else {
            manifest.state = .needsCourt
            save()
            return
        }
        manifest.state = .finishing
        save()
        UIApplication.shared.isIdleTimerDisabled = true
        let background = UIApplication.shared.beginBackgroundTask(withName: "finish match")
        defer {
            UIApplication.shared.endBackgroundTask(background)
            UIApplication.shared.isIdleTimerDisabled = false
            finishProgress = nil
        }
        do {
            finishingStep = "Analysing the last of the recording…"
            let scheduler = try await analysisScheduler()
            try await scheduler.finish(segments: manifest.segments, totalFrames: manifest.totalFrames)
            finishingStep = manifest.liveCourt == true ? "Putting the points together…" : "Finding the far player…"
            let snapshot = manifest
            let finisher: CourtFinisher
            do {
                finisher = try await Task.detached(priority: .userInitiated) { try CourtFinisher(manifest: snapshot) }.value
            } catch CameraError.noFeaturesInCalibrationFrame {
                // The tapped frame can't anchor the camera track: tap again on another.
                manifest.courtCorners = nil
                manifest.band = nil
                manifest.state = .needsCourt
                manifest.lastError = SetupError.unusableFrame.localizedDescription
                finishingStep = ""
                error = manifest.lastError
                save()
                return
            }
            let result = try await Task.detached(priority: .userInitiated) { [weak self] in
                try finisher.run { progress in
                    Task { @MainActor [weak self] in self?.finishProgress = progress }
                }
            }.value
            finishProgress = nil
            finishingStep = "Cutting the reel…"
            let segments = result.reel.segments.map { (start: $0.start, end: $0.stop) }
            guard !segments.isEmpty else {
                // Not an error to retry: nothing in the recording looked like a point.
                manifest.reel = nil
                manifest.state = .finished
                manifest.lastError = "No points were found in this recording."
                finishingStep = ""
                save()
                return
            }
            let reelFile = "reel.mov"
            try await ReelExporter.export(manifest: manifest, segments: segments,
                                          to: MatchStore.file(reelFile, of: manifest.id))
            manifest.reel = .init(file: reelFile, points: segments.count,
                                  seconds: segments.reduce(0) { $0 + $1.end - $1.start },
                                  nearServes: result.nearServes.count, farServes: result.farServes.count,
                                  pointEnds: result.pointEnds.count)
            manifest.state = .finished
            manifest.lastError = nil
            #if !DEBUG
            try? FileManager.default.removeItem(at: MatchStore.folder(manifest.id).appendingPathComponent("proxies"))
            #endif
        } catch {
            manifest.state = .failed
            manifest.lastError = error.localizedDescription
            #if DEBUG
            print("[finish] failed: \(String(reflecting: error))")
            #endif
            self.error = error.localizedDescription
        }
        finishingStep = ""
        save()
    }

    func updateInfo(_ info: MatchManifest.Info) {
        manifest.info = info
        save()
    }

    func update(_ change: (inout MatchManifest) -> Void) {
        change(&manifest)
        save()
    }

    // ── internals ─────────────────────────────────────────────────────────

    private func endPart() async {
        // Once only: Stop and an interruption can both arrive while the
        // writers are finishing.
        guard isRecording, !endingPart else { return }
        endingPart = true
        defer { endingPart = false }
        camera.setHandlers(video: nil, audio: nil)   // returns after any frame in flight
        await master?.finish()
        await proxies?.finish()
        let frames = frameCounter.value + 1
        if !manifest.parts.isEmpty { manifest.parts[manifest.parts.count - 1].frameCount = frames }
        master = nil
        proxies = nil
        recordingSince = nil
        UIApplication.shared.isIdleTimerDisabled = false
        save()
    }

    private func segmentFinished(_ segment: MatchManifest.Segment) async {
        manifest.segments.append(segment)
        manifest.segments.sort { $0.index < $1.index }
        save()
        await scheduler?.enqueue(segment)
    }

    /// The match's analysis, restored from its log the first time (off the
    /// main thread; concurrent callers share one restore).
    private func analysisScheduler() async throws -> AnalysisScheduler {
        if let scheduler { return scheduler }
        let opening = schedulerOpening ?? Task { [manifest] in try await AnalysisScheduler.open(manifest: manifest) }
        schedulerOpening = opening
        let made = try await opening.value
        if scheduler == nil {
            scheduler = made
            // Weak at the OUTER closure: the scheduler keeps this handler, so a
            // strong capture here would keep the controller (and its
            // scheduler) alive after the match is closed.
            await made.setStatusHandler { [weak self] status in
                Task { @MainActor [weak self] in
                    self?.analysisStatus = status
                    self?.manifest.samplesAnalysed = status.samplesAnalysed
                }
            }
            Task { await made.drain() }
        }
        return scheduler!
    }

    private func save() {
        do { try MatchStore.save(manifest) } catch { self.error = "Could not save the match: \(error.localizedDescription)" }
    }

    /// Where the next part starts on the timeline: after the previous one, on
    /// the grid where pose and camera samples coincide.
    static func nextPartStart(after parts: [MatchManifest.Part], grid: Int) -> Int {
        guard let last = parts.last else { return 0 }
        let end = last.firstSourceFrame + last.frameCount
        return (end + grid - 1) / grid * grid
    }

    // ── after a kill ──────────────────────────────────────────────────────

    /// A match the app died while recording: settle its last part from what
    /// is on disk and mark it paused, so it can be resumed or finished.
    static func recoverIfInterrupted(_ manifest: inout MatchManifest) async {
        guard manifest.state == .recording || manifest.state == .finishing else { return }
        if manifest.state == .recording, var last = manifest.parts.last, last.frameCount == 0 {
            let asset = AVURLAsset(url: MatchStore.file(last.file, of: manifest.id))
            let seconds = (try? await asset.load(.duration).seconds) ?? 0
            let frames = seconds * manifest.sourceFPS
            let inMaster = frames.isFinite && frames >= 0 && frames < 1e9 ? Int(frames.rounded()) : 0
            // A proxy segment can reach past the master's last fragment; the
            // part must cover both, or the next part would overlap analysed frames.
            let stride = PerceiveRules.stride(sourceFPS: manifest.sourceFPS).stride
            let inProxies = manifest.segments.filter { $0.firstSourceFrame >= last.firstSourceFrame }
                .map { $0.firstSourceFrame + $0.count * stride - last.firstSourceFrame }.max() ?? 0
            last.frameCount = max(inMaster, inProxies)
            manifest.parts[manifest.parts.count - 1] = last
            manifest.state = .paused
        } else if manifest.state == .finishing {
            manifest.state = .failed
            manifest.lastError = "The app closed while the reel was being made. Tap Finish to carry on from where it stopped."
        }
        // Proxy files of a segment that never finished are unreadable; drop them.
        let known = Set(manifest.segments.flatMap { [$0.nearFile, $0.farFile].compactMap { $0 } })
        let proxies = MatchStore.folder(manifest.id).appendingPathComponent("proxies")
        for name in (try? FileManager.default.contentsOfDirectory(atPath: proxies.path)) ?? []
        where !known.contains("proxies/" + name) {
            try? FileManager.default.removeItem(at: proxies.appendingPathComponent(name))
        }
        try? MatchStore.save(manifest)
    }
}

/// The last frame index the camera thread wrote, read by the main actor.
final class FrameCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var last = -1
    func set(_ value: Int) { lock.withLock { last = value } }
    var value: Int { lock.withLock { last } }
}

private func gcd(_ a: Int, _ b: Int) -> Int { b == 0 ? a : gcd(b, a % b) }
