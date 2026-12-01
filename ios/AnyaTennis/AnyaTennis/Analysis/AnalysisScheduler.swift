// AnalysisScheduler.swift
//
// The part of analysis that runs while recording: the NEAR pose pass, a
// segment at a time:
//
//   proxy segment (2 s) -> decode -> near pose (NearPass) -> perception.log
//
// It needs no court, so it runs from the first frame; everything that needs
// the court (the far pass, the camera track, stages 5-8) runs after Stop in
// CourtFinisher, once the corners are tapped. It runs behind the camera by
// however long a segment takes, and catches up when it can. Recording always
// wins: when the phone gets hot (thermal state serious or worse) it pauses
// between segments and the backlog drains after Stop.
//
// Invariant: perception.log holds one entry per pose sample, in order, with
// no holes (gaps between parts are logged as nobody seen), so after a kill it
// resumes where it got to, and the finisher can walk it sample by sample.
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
        var pausedForHeat = false
    }

    let matchID: String
    private let nearPass: NearPass
    private let log: PerceptionLog
    private let sourceFPS: Double
    private let poseStride: Int
    private var nextSourceFrame = 0                      // the next pose sample the log needs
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
        for segment in manifest.segments { insert(segment) }
    }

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
              segment.firstSourceFrame + segment.count * poseStride > nextSourceFrame else { return }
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
    }

    // ── one segment ───────────────────────────────────────────────────────

    private func analyse(_ segment: MatchManifest.Segment) async throws {
        try fillGap(upTo: segment.firstSourceFrame)
        let near = try await ProxySegmentReader(url: MatchStore.folder(matchID).appendingPathComponent(segment.nearFile))
        var frame = near.next()
        for i in 0..<segment.count {
            let sourceFrame = segment.firstSourceFrame + i * poseStride
            // Frames are matched to samples by timestamp, so a frame the
            // encoder dropped leaves one sample empty instead of shifting
            // every later one.
            while let f = frame, f.sample < i { frame = near.next() }
            guard sourceFrame >= nextSourceFrame else { continue }   // already in the log
            var row = PassRow()
            if let f = frame, f.sample == i { row = try autoreleasepool { try nearPass.people(in: f.pixels) } }
            try log.append([LoggedSample(sourceFrame: sourceFrame, cameraWarp: nil,
                                         perceived: PerceivedSample(near: row, far: PassRow()))], sync: false)
            nextSourceFrame = sourceFrame + poseStride
            status.nearPlayers = row.confidences.filter { !$0.isNaN }.count
        }
        // A segment cut short (kill mid-write) leaves its tail samples empty.
        try fillGap(upTo: segment.firstSourceFrame + segment.count * poseStride)
        try log.append([], sync: true)
    }

    /// Nobody-seen samples for timeline frames no segment covers (the seam
    /// between two recording parts, or a lost segment).
    private func fillGap(upTo sourceFrame: Int) throws {
        let empty = PerceivedSample(near: PassRow(), far: PassRow())
        while nextSourceFrame < sourceFrame {
            try log.append([LoggedSample(sourceFrame: nextSourceFrame, cameraWarp: nil, perceived: empty)], sync: false)
            nextSourceFrame += poseStride
        }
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
