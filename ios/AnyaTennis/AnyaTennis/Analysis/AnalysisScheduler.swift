// AnalysisScheduler.swift
//
// The part of analysis that runs while recording, a segment at a time:
//
//   near proxy (2 s) -> decode -> near pose (NearPass)          -> perception.log
//   and, with the court tapped BEFORE recording (manifest.liveCourt):
//   far proxy  (2 s) -> decode -> far pose (FarPass)            \
//   near frame, every camera sample -> registration (SampleRegistrar) -> finish.log
//
// The near pass needs no court, so it always runs from the first frame. With
// the court tapped after Stop, everything that needs it (the far pass, the
// camera track, stages 5-8) runs then, in CourtFinisher. With the court known
// up front, the far pass and camera registration run here too and write
// finish.log exactly as CourtFinisher would, so at Stop the finisher only
// replays the two logs (stages 5-8 take milliseconds) and the reel is cut.
//
// It runs behind the camera by however long a segment takes, and catches up
// when it can. Recording always wins: when the phone gets hot (thermal state
// serious or worse) it pauses between segments and the backlog drains after
// Stop.
//
// Invariants: perception.log holds one entry per pose sample, in order, with
// no holes (gaps between parts are logged as nobody seen), so after a kill it
// resumes where it got to, and the finisher can walk it sample by sample.
// finish.log is the same samples in the same order, never ahead of
// perception.log (each sample's near entry is written first); if the live far
// work stops (a lost far segment), the finisher picks up from where it ends.
import Anya2Engine
import Anya2Perception
import AVFoundation
import Foundation

actor AnalysisScheduler {
    struct Status: Sendable {
        var samplesAnalysed = 0
        var secondsAnalysed = 0.0
        var segmentsWaiting = 0
        var nearPlayers = 0
        var farPlayers = 0
        var live = false                                 // far pass + camera running live
        var pausedForHeat = false
    }

    /// The court-known half: far pass + camera registration into finish.log.
    private struct LiveCourt {
        let farPass: FarPass
        let offset: (x: Int, y: Int)                     // the band inside the far proxy frame
        let registrar: SampleRegistrar
        let log: PerceptionLog
        let cameraStep: Int
        var next: Int                                    // the next pose sample finish.log needs
    }

    let matchID: String
    private let nearPass: NearPass
    private let log: PerceptionLog
    private let sourceFPS: Double
    private let poseStride: Int
    private var nextSourceFrame = 0                      // the next pose sample perception.log needs
    private var live: LiveCourt?                         // nil: court tapped after Stop, or live far work stopped
    private var queue: [MatchManifest.Segment] = []      // sorted by index, no repeats
    private var queuedIndices = Set<Int>()
    private var running = false
    private var ignoreHeat = false                       // set at Stop; the running loop reads it
    private var status = Status()
    private var onStatus: (@Sendable (Status) -> Void)?

    /// Resume from the perception log or start fresh. Off the main thread: a
    /// long match's log takes a moment to read.
    static func open(manifest: MatchManifest) async throws -> AnalysisScheduler {
        try await Task.detached(priority: .userInitiated) { try AnalysisScheduler(manifest: manifest) }.value
    }

    private init(manifest: MatchManifest) throws {
        matchID = manifest.id
        sourceFPS = manifest.sourceFPS
        poseStride = PerceiveRules.stride(sourceFPS: manifest.sourceFPS).stride
        let log = PerceptionLog(url: MatchStore.file("perception.log", of: manifest.id))
        // Entries are in order by construction; the next sample is after the last.
        var last = -1
        log.readEach { last = max(last, $0.sourceFrame) }
        let next = last < 0 ? 0 : last + poseStride
        nextSourceFrame = next
        status = Status(samplesAnalysed: next / poseStride, secondsAnalysed: Double(next) / manifest.sourceFPS)
        self.log = log
        nearPass = NearPass(model: try Anya2Perception.PoseModel(compiledModelURL: Self.modelURL()))
        if manifest.liveCourt == true { live = try Self.liveCourt(manifest: manifest, nearNext: next, poseStride: poseStride) }
        status.live = live != nil
        for segment in manifest.segments { insert(segment) }
    }

    /// The far pass and camera registration for a court tapped before
    /// recording, resuming after what finish.log already holds.
    private static func liveCourt(manifest: MatchManifest, nearNext: Int, poseStride: Int) throws -> LiveCourt? {
        guard let corners = manifest.courtCorners?.map({ (x: $0.x, y: $0.y) }),
              let band = CourtFinisher.farBand(of: manifest) else { return nil }
        let calibration = try CalibrationFrame.load(matchID: manifest.id)
        let reference = try calibration.withGray { try CameraReference(calibrationFrame: $0, courtCorners: corners) }
        let log = PerceptionLog(url: MatchStore.file("finish.log", of: manifest.id))
        var last = -1
        log.readEach { last = max(last, $0.sourceFrame) }
        var next = last < 0 ? 0 : last + poseStride
        if next > nearNext {
            // Ahead of perception.log (it can't be, unless the disk lost the
            // near log's tail): not trusted, start the far work again.
            CourtFinisher.reset(matchID: manifest.id)
            next = 0
        }
        // One model instance per pass (Core ML re-plans when an instance's input shape changes).
        return LiveCourt(farPass: FarPass(model: try Anya2Perception.PoseModel(compiledModelURL: modelURL()), band: band),
                         offset: FarPass.alignedCrop(of: band).offset, registrar: SampleRegistrar(reference: reference),
                         log: log, cameraStep: CameraRules.sampleStep(sourceFPS: manifest.sourceFPS), next: next)
    }

    /// The first pose sample either log still needs.
    private var cursor: Int { min(nextSourceFrame, live?.next ?? nextSourceFrame) }

    static func modelURL() throws -> URL {
        guard let url = Bundle.main.url(forResource: "PoseModel", withExtension: "mlmodelc") else {
            throw CocoaError(.fileNoSuchFile)
        }
        return url
    }

    func setStatusHandler(_ handler: @escaping @Sendable (Status) -> Void) {
        onStatus = handler
        handler(status)
    }

    /// A new segment is on disk.
    func enqueue(_ segment: MatchManifest.Segment) {
        insert(segment)
        publish()
        if !running { Task { await drain() } }
    }

    /// Queue `segment` unless it is queued already or the log covers it,
    /// keeping the queue in timeline order (segments can finish writing out
    /// of order).
    private func insert(_ segment: MatchManifest.Segment) {
        guard !queuedIndices.contains(segment.index),
              segment.firstSourceFrame + segment.count * poseStride > cursor else { return }
        queuedIndices.insert(segment.index)
        let at = queue.firstIndex { $0.index > segment.index } ?? queue.count
        queue.insert(segment, at: at)
    }

    /// Analyse everything queued (one loop at a time).
    func drain() async {
        guard !running else { return }
        running = true
        defer { running = false }
        while let segment = queue.first {
            if !ignoreHeat, ProcessInfo.processInfo.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue {
                status.pausedForHeat = true
                publish()
                try? await Task.sleep(for: .seconds(5))
                continue
            }
            status.pausedForHeat = false
            do { try await analyse(segment) } catch {
                // An unreadable segment (e.g. cut short by a kill) or a pose
                // failure counts as nobody seen: the timeline must not stall.
                // The live far work stops; the finisher does the rest from the master.
                stopLive()
                try? fillGap(upTo: segment.firstSourceFrame + segment.count * poseStride)
            }
            queue.removeFirst()
            queuedIndices.remove(segment.index)
            publish()
        }
    }

    /// Every recorded segment analysed (Stop): the near log is complete up to
    /// the end of the recording. `segments`: the manifest's, so nothing still
    /// in flight is missed. `totalFrames`: the timeline's end.
    func finish(segments: [MatchManifest.Segment], totalFrames: Int) async throws {
        ignoreHeat = true
        for segment in segments { insert(segment) }
        while running || !queue.isEmpty {
            if !running { await drain() } else { try? await Task.sleep(for: .milliseconds(100)) }
        }
        try fillGap(upTo: totalFrames)
        try log.append([], sync: true)
        try live?.log.append([], sync: true)
    }

    // ── one segment ───────────────────────────────────────────────────────

    private func analyse(_ segment: MatchManifest.Segment) async throws {
        try fillGap(upTo: segment.firstSourceFrame)
        let folder = MatchStore.folder(matchID)
        let end = segment.firstSourceFrame + segment.count * poseStride
        // No far proxy for a segment the live far work still needs (its writer
        // failed): stop here, the finisher does the rest from the master.
        if let live, live.next < end, segment.farFile == nil { stopLive() }
        let near = try await ProxySegmentReader(url: folder.appendingPathComponent(segment.nearFile))
        let far: ProxySegmentReader?
        if let live, live.next < end, let farFile = segment.farFile {
            far = try await ProxySegmentReader(url: folder.appendingPathComponent(farFile))
        } else {
            far = nil
        }
        var frame = near.next(), farFrame = far?.next()
        for i in 0..<segment.count {
            let sourceFrame = segment.firstSourceFrame + i * poseStride
            // Frames are matched to samples by timestamp, so a frame the
            // encoder dropped leaves one sample empty instead of shifting
            // every later one.
            while let f = frame, f.sample < i { frame = near.next() }
            while let f = farFrame, f.sample < i { farFrame = far?.next() }
            let nearPixels = frame.flatMap { $0.sample == i ? $0.pixels : nil }
            if sourceFrame >= nextSourceFrame {
                var row = PassRow()
                if let nearPixels { row = try autoreleasepool { try nearPass.people(in: nearPixels) } }
                try log.append([LoggedSample(sourceFrame: sourceFrame, cameraWarp: nil,
                                             perceived: PerceivedSample(near: row, far: PassRow()))], sync: false)
                nextSourceFrame = sourceFrame + poseStride
                status.nearPlayers = row.confidences.filter { !$0.isNaN }.count
            }
            if var court = live, sourceFrame >= court.next {
                // As CourtFinisher.run writes it: far people, the warp, near empty.
                var farRow = PassRow()
                if let f = farFrame, f.sample == i {
                    farRow = try autoreleasepool { try court.farPass.people(in: f.pixels, offset: court.offset) }
                }
                var warp: Homography?? = nil
                if sourceFrame % court.cameraStep == 0 {
                    warp = .some(nearPixels.flatMap { pixels in
                        let gray = grayscale(of: pixels)
                        return gray.pixels.withUnsafeBufferPointer {
                            court.registrar.register(GrayFrame(pixels: $0.baseAddress!, width: gray.width,
                                                               height: gray.height, bytesPerRow: gray.width))
                        }
                    })
                }
                try court.log.append([LoggedSample(sourceFrame: sourceFrame, cameraWarp: warp,
                                                   perceived: PerceivedSample(near: PassRow(), far: farRow))], sync: false)
                court.next = sourceFrame + poseStride
                live = court
                status.farPlayers = farRow.confidences.filter { !$0.isNaN }.count
            }
        }
        // A segment cut short (kill mid-write) leaves its tail samples empty.
        try fillGap(upTo: end)
        try log.append([], sync: true)
        try live?.log.append([], sync: true)
    }

    /// Nobody-seen samples for timeline frames no segment covers (the seam
    /// between two recording parts, or a lost segment). For the camera, a
    /// failed registration, as CourtFinisher logs a sample with no frame.
    private func fillGap(upTo sourceFrame: Int) throws {
        let empty = PerceivedSample(near: PassRow(), far: PassRow())
        while nextSourceFrame < sourceFrame {
            try log.append([LoggedSample(sourceFrame: nextSourceFrame, cameraWarp: nil, perceived: empty)], sync: false)
            nextSourceFrame += poseStride
        }
        // finish.log never gets ahead of perception.log.
        while var court = live, court.next < min(sourceFrame, nextSourceFrame) {
            let warp: Homography?? = court.next % court.cameraStep == 0 ? .some(nil) : nil
            try court.log.append([LoggedSample(sourceFrame: court.next, cameraWarp: warp, perceived: empty)], sync: false)
            court.next += poseStride
            live = court
        }
    }

    /// No more live far work: finish.log ends where it got to.
    private func stopLive() {
        try? live?.log.append([], sync: true)
        live = nil
        status.live = false
    }

    private func publish() {
        status.samplesAnalysed = nextSourceFrame / poseStride
        status.secondsAnalysed = Double(nextSourceFrame) / sourceFPS
        status.segmentsWaiting = queue.count
        onStatus?(status)
    }
}

/// Decodes one proxy segment to BGRA frames (BT.601, see YUVConversion), each with the pose sample it
/// belongs to (from its timestamp: ProxyRecorder writes sample k at k/15 s).
final class ProxySegmentReader {
    private let reader: AVAssetReader
    private let output: AVAssetReaderTrackOutput

    init(url: URL) async throws {
        let asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw CocoaError(.fileReadCorruptFile)
        }
        reader = try AVAssetReader(asset: asset)
        // Raw YUV, converted below with BT.601 as Python's decoder does
        // (bgraBT601), not with the file's tagged matrix.
        output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange])
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? CocoaError(.fileReadCorruptFile) }
    }

    func next() -> (sample: Int, pixels: CVPixelBuffer)? {
        while let sample = output.copyNextSampleBuffer() {
            guard let pixels = CMSampleBufferGetImageBuffer(sample) else { continue }
            let seconds = CMSampleBufferGetPresentationTimeStamp(sample).seconds
            guard seconds.isFinite else { continue }
            return (Int((seconds * 15).rounded()), bgraBT601(fromVideoRangeYUV: pixels))
        }
        return nil
    }
}
