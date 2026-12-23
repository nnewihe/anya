// CourtFinisher.swift
//
// After Stop, once the court is known: everything that needs the court, for
// every pose sample finish.log does not cover yet, then the anya2 result.
// With the court tapped BEFORE recording, AnalysisScheduler already wrote
// finish.log live, so normally nothing is left but the replay; any stretch it
// missed (a heat backlog it never got to, a lost far segment) is done here
// from the master, as for a court tapped after Stop.
//
//   thread 1  the master, decoded in order; the far band cropped out of
//             every pose-sample frame as BT.601 BGRA        (video decoder)
//   thread 2  the near proxy's camera-sample frames, registered against the
//             tapped frame in order (SampleRegistrar)        (CPU, OpenCV)
//   caller    per sample, in order: the near people from perception.log, the
//             far pass on the band (FarPass), the warp -> LiveMatchAnalysis,
//             and finish.log                                 (Neural Engine / GPU)
//
// The three use different hardware, so they overlap: the wait after the taps
// is about the slowest of the three, not their sum (README "Court after Stop").
//
// Resumable: finish.log holds the far people + warp of every sample done, so
// after a kill DeferredLog replays perception.log + finish.log into the
// analysis in seconds and the loop carries on from the next sample.
import Anya2Engine
import Anya2Perception
import AVFoundation
import Foundation

final class CourtFinisher {
    struct Progress: Sendable {
        var samplesDone = 0
        var samplesTotal = 0
        var pausedForHeat = false
        var secondsLeft: Double?
    }

    enum FinishError: LocalizedError {
        case noCourt
        var errorDescription: String? { "The court hasn't been tapped yet." }
    }

    private let manifest: MatchManifest
    private let analysis: LiveMatchAnalysis
    private let farPass: FarPass
    private let reference: CameraReference
    private let nearLog: PerceptionLog
    private let finishLog: PerceptionLog
    private let poseStride: Int
    private let cancelled = Atomic(false)

    /// Build the analysis from the tapped court and replay what finish.log
    /// already holds. Throws CameraError.noFeaturesInCalibrationFrame when the
    /// tapped frame can't anchor the camera track (pick another frame).
    init(manifest: MatchManifest) throws {
        guard let corners = manifest.courtCorners?.map({ (x: $0.x, y: $0.y) }), let band = Self.farBand(of: manifest) else {
            throw FinishError.noCourt
        }
        self.manifest = manifest
        let calibration = try CalibrationFrame.load(matchID: manifest.id)
        reference = try calibration.withGray { try CameraReference(calibrationFrame: $0, courtCorners: corners) }
        analysis = LiveMatchAnalysis(reference: reference, referenceHomography: Homography(courtCorners: corners),
                                     sourceFPS: manifest.sourceFPS, walkingModel: try WalkingModel.bundled())
        poseStride = analysis.poseStride
        farPass = FarPass(model: try Anya2Perception.PoseModel(compiledModelURL: AnalysisScheduler.modelURL()), band: band)
        nearLog = PerceptionLog(url: MatchStore.file("perception.log", of: manifest.id))
        finishLog = PerceptionLog(url: MatchStore.file("finish.log", of: manifest.id))
        let analysis = self.analysis
        DeferredLog.readEach(near: nearLog, finish: finishLog) {
            analysis.replay($0.perceived, sourceFrame: $0.sourceFrame, cameraWarp: $0.cameraWarp)
        }
    }

    /// The match's far band (source pixels), from its manifest.
    static func farBand(of manifest: MatchManifest) -> FarBand? {
        guard let b = manifest.band else { return nil }
        return FarBand(x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2,
                       scaleX: Double(manifest.sourceWidth) / Double(Court.ANALYSIS_WIDTH),
                       scaleY: Double(manifest.sourceHeight) / Double(Court.ANALYSIS_HEIGHT))
    }

    /// Forget the court's work so far (the corners were re-tapped).
    static func reset(matchID: String) {
        try? FileManager.default.removeItem(at: MatchStore.file("finish.log", of: matchID))
    }

    func cancel() { cancelled.set(true) }

    /// Run the rest of the match (blocking: call off the main thread) and
    /// return anya2's result.
    func run(progress: @escaping (Progress) -> Void) throws -> BatchResult {
        let start = analysis.expectedSourceFrame
        var total = 0
        nearLog.readEach { _ in total += 1 }
        var status = Progress(samplesDone: start / poseStride, samplesTotal: total)
        progress(status)

        // Producers, bounded so a fast decoder can't fill memory.
        let farFrames = BlockingQueue<(frame: Int, pixels: CVPixelBuffer)>(capacity: 12)
        let warps = BlockingQueue<(frame: Int, warp: Homography?)>(capacity: 64)
        let crop = farPass.alignedCrop
        let manifest = self.manifest, poseStride = self.poseStride, cancelled = self.cancelled
        let cameraStep = CameraRules.sampleStep(sourceFPS: manifest.sourceFPS)
        let registrar = SampleRegistrar(reference: reference)
        Thread.detachNewThread {
            MasterBandReader.read(manifest: manifest, region: crop.region, poseStride: poseStride, from: start,
                                  cancelled: { cancelled.value }) { farFrames.put($0) }
            farFrames.close()
        }
        Thread.detachNewThread {
            Self.registerCameraSamples(manifest: manifest, registrar: registrar, poseStride: poseStride,
                                       cameraStep: cameraStep, from: start, cancelled: { cancelled.value }) { warps.put($0) }
            warps.close()
        }
        defer { cancelled.set(true); farFrames.close(); warps.close() }

        var nextFar = farFrames.take(), nextWarp = warps.take()
        var entries = nearLog.reader()
        let began = Date()
        var doneHere = 0
        while let entry = entries.next() {
            guard entry.sourceFrame >= start else { continue }
            if cancelled.value { throw CancellationError() }
            let frame = entry.sourceFrame
            // The far people: the band of this sample's master frame, if there is one.
            while let far = nextFar, far.frame < frame { nextFar = farFrames.take() }
            var farRow = PassRow()
            if let far = nextFar, far.frame == frame {
                farRow = try autoreleasepool { try farPass.people(in: far.pixels, offset: crop.offset) }
            }
            // The camera: registered on thread 2 (failed = .some(nil)).
            var warp: Homography?? = nil
            if analysis.camera.isSampleFrame(frame) {
                while let w = nextWarp, w.frame < frame { nextWarp = warps.take() }
                warp = .some(nextWarp.flatMap { $0.frame == frame ? $0.warp : nil })
            }
            analysis.replay(PerceivedSample(near: entry.perceived.near, far: farRow), sourceFrame: frame, cameraWarp: warp)
            doneHere += 1
            try finishLog.append([LoggedSample(sourceFrame: frame, cameraWarp: warp,
                                               perceived: PerceivedSample(near: PassRow(), far: farRow))],
                                 sync: doneHere % 30 == 0)
            status.samplesDone += 1
            if doneHere % 15 == 0 {
                let rate = Double(doneHere) / Date().timeIntervalSince(began)
                status.secondsLeft = rate > 0 ? Double(status.samplesTotal - status.samplesDone) / rate : nil
                status.pausedForHeat = false
                // The phone first: rest while it is hot, as live analysis does.
                while ProcessInfo.processInfo.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue,
                      !cancelled.value {
                    status.pausedForHeat = true
                    progress(status)
                    Thread.sleep(forTimeInterval: 5)
                }
                progress(status)
            }
        }
        try finishLog.append([], sync: true)
        status.samplesDone = status.samplesTotal
        status.secondsLeft = 0
        progress(status)
        return analysis.finish()
    }

    /// Thread 2: every camera-sample frame from `from` on, registered in order.
    private static func registerCameraSamples(manifest: MatchManifest, registrar: SampleRegistrar, poseStride: Int,
                                              cameraStep: Int, from start: Int, cancelled: () -> Bool,
                                              emit: ((frame: Int, warp: Homography?)) -> Void) {
        let folder = MatchStore.folder(manifest.id)
        let semaphore = DispatchSemaphore(value: 0)
        for segment in manifest.segments.sorted(by: { $0.index < $1.index }) {
            guard !cancelled() else { return }
            let end = segment.firstSourceFrame + segment.count * poseStride
            guard end > start, (0..<segment.count).contains(where: {
                (segment.firstSourceFrame + $0 * poseStride) % cameraStep == 0
            }) else { continue }
            // ProxySegmentReader's init is async (asset loading); wait for it here.
            var reader: ProxySegmentReader?
            Task.detached { reader = try? await ProxySegmentReader(url: folder.appendingPathComponent(segment.nearFile)); semaphore.signal() }
            semaphore.wait()
            guard let reader else { continue }   // unreadable: its camera samples count as failed
            while let sample = reader.next() {
                let frame = segment.firstSourceFrame + sample.sample * poseStride
                guard sample.sample < segment.count, frame >= start, frame % cameraStep == 0 else { continue }
                let gray = grayscale(of: sample.pixels)
                let warp = gray.pixels.withUnsafeBufferPointer {
                    registrar.register(GrayFrame(pixels: $0.baseAddress!, width: gray.width, height: gray.height,
                                                 bytesPerRow: gray.width))
                }
                emit((frame, warp))
            }
        }
    }
}

/// The far band out of the master, for every pose sample, in timeline order.
enum MasterBandReader {
    /// Decode each part (every frame: HEVC is long-GOP) and emit the BT.601
    /// crop of the frame each pose sample takes -- the first frame at or after
    /// the sample, as ProxyRecorder picks frames while recording.
    static func read(manifest: MatchManifest, region: (x: Int, y: Int, width: Int, height: Int), poseStride: Int,
                     from start: Int, cancelled: () -> Bool, emit: ((frame: Int, pixels: CVPixelBuffer)) -> Void) {
        let folder = MatchStore.folder(manifest.id)
        for part in manifest.parts {
            let end = part.firstSourceFrame + part.frameCount
            guard end > start, !cancelled() else { continue }
            let asset = AVURLAsset(url: folder.appendingPathComponent(part.file))
            let semaphore = DispatchSemaphore(value: 0)
            var track: AVAssetTrack?
            Task.detached { track = try? await asset.loadTracks(withMediaType: .video).first; semaphore.signal() }
            semaphore.wait()
            guard let track, let reader = try? AVAssetReader(asset: asset) else { continue }
            // Resuming mid-part: start a little before, so decoding begins at a keyframe.
            let resumeAt = Double(max(0, start - part.firstSourceFrame)) / manifest.sourceFPS
            if resumeAt > 2 {
                reader.timeRange = CMTimeRange(start: CMTime(seconds: resumeAt - 2, preferredTimescale: 600),
                                               duration: .positiveInfinity)
            }
            let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange])
            output.alwaysCopiesSampleData = false
            reader.add(output)
            guard reader.startReading() else { continue }
            // Pose samples sit on the timeline grid (parts start on it).
            var wanted = max(part.firstSourceFrame, start)
            wanted += (poseStride - (wanted - part.firstSourceFrame) % poseStride) % poseStride
            while wanted < end, let sample = output.copyNextSampleBuffer() {
                if cancelled() { reader.cancelReading(); return }
                let seconds = CMSampleBufferGetPresentationTimeStamp(sample).seconds
                guard seconds.isFinite, let pixels = CMSampleBufferGetImageBuffer(sample) else { continue }
                let frame = part.firstSourceFrame + Int((seconds * manifest.sourceFPS).rounded())
                guard frame >= wanted else { continue }
                let crop = autoreleasepool { bgraBT601(fromVideoRangeYUV: pixels, region: region) }
                // Normally one sample; more only if the camera dropped the wanted frame.
                while wanted <= frame && wanted < end {
                    emit((wanted, crop))
                    wanted += poseStride
                }
            }
            reader.cancelReading()
        }
    }
}

/// A bounded first-in first-out queue between one producer thread and one
/// consumer. `take` returns nil once the queue is closed and empty.
final class BlockingQueue<Element>: @unchecked Sendable {
    private let condition = NSCondition()
    private var items: [Element] = []
    private var closed = false
    private let capacity: Int

    init(capacity: Int) { self.capacity = capacity }

    func put(_ item: Element) {
        condition.lock()
        defer { condition.unlock() }
        while items.count >= capacity && !closed { condition.wait() }
        guard !closed else { return }
        items.append(item)
        condition.broadcast()
    }

    func take() -> Element? {
        condition.lock()
        defer { condition.unlock() }
        while items.isEmpty && !closed { condition.wait() }
        guard !items.isEmpty else { return nil }
        let item = items.removeFirst()
        condition.broadcast()
        return item
    }

    /// No more items; wakes anyone waiting. Items already queued can still be taken.
    func close() {
        condition.lock()
        closed = true
        condition.broadcast()
        condition.unlock()
    }
}

/// A flag shared between threads.
final class Atomic: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: Bool
    init(_ value: Bool) { stored = value }
    var value: Bool { lock.withLock { stored } }
    func set(_ value: Bool) { lock.withLock { stored = value } }
}
