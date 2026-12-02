// ProxyRecorder.swift
//
// What live analysis reads: the pose-sample frames (every 2nd frame at 30 fps
// = 15 Hz) as small H.264 streams, cut into 2-second segment files:
//   proxies/near-00001.mp4   960x540 whole frame
//   proxies/far-00001.mp4    the far band, native resolution -- only when the
//                            court was tapped before recording (FrameScaler)
// Segments let analysis run behind the camera without holding frames in
// memory, survive a kill (finished segments are on disk), and are the same
// pictures Python's _proxy540.mp4 / _farband.mp4 hold. With the court tapped
// after Stop there is no far stream: the finisher crops the band from the master.
//
// Frames are placed on the timeline by their presentation time, not by
// counting: if the camera ever drops a frame, later frames keep their true
// source-frame numbers, and a missed sample is filled with the next frame.
import AVFoundation

final class ProxyRecorder {
    static let samplesPerSegment = 30            // 2 s at 15 Hz

    let poseStride: Int                          // source frames per pose sample
    let folder: URL
    /// Awaited when a segment file pair is complete, so `finish()` returns
    /// only after every segment has been handed on.
    var onSegment: ((MatchManifest.Segment) async -> Void)?

    private let scaler: FrameScaler
    private let sourceFPS: Double
    private let firstSourceFrame: Int            // where this part starts on the timeline
    private var firstPTS: CMTime?
    private var nextSample: Int                  // next pose-sample source frame wanted
    private var nextSegmentIndex: Int
    private var current: (index: Int, firstSourceFrame: Int, count: Int, near: SegmentWriter, far: SegmentWriter?)?
    private var pendingFinishes: [Task<Void, Never>] = []

    init(folder: URL, scaler: FrameScaler, sourceFPS: Double, poseStride: Int, firstSourceFrame: Int,
         firstSegmentIndex: Int) {
        self.folder = folder; self.scaler = scaler; self.sourceFPS = sourceFPS
        self.poseStride = poseStride; self.firstSourceFrame = firstSourceFrame
        nextSample = firstSourceFrame
        nextSegmentIndex = firstSegmentIndex
    }

    /// The timeline frame of a camera frame.
    func sourceFrame(of sample: CMSampleBuffer) -> Int {
        let pts = CMSampleBufferGetPresentationTimeStamp(sample)
        if firstPTS == nil { firstPTS = pts }
        return firstSourceFrame + Int(((pts - firstPTS!).seconds * sourceFPS).rounded())
    }

    /// Feed every camera frame, in order.
    func append(_ sample: CMSampleBuffer, sourceFrame: Int) {
        guard sourceFrame >= nextSample, let pixels = CMSampleBufferGetImageBuffer(sample) else { return }
        guard let near = scaler.near(pixels) else { return }
        let far = scaler.far(pixels)
        // Normally one sample; more only if the camera dropped the wanted frame.
        while nextSample <= sourceFrame {
            write(near: near, far: far, sampleFrame: nextSample)
            nextSample += poseStride
        }
    }

    /// Close the open segment and wait for every segment to be on disk and
    /// handed on, in order.
    func finish() async {
        closeSegment()
        for task in pendingFinishes { await task.value }
        pendingFinishes.removeAll()
    }

    /// False once a segment writer has failed (e.g. the disk is full).
    var isHealthy: Bool { current.map { $0.near.isHealthy && $0.far?.isHealthy != false } ?? true }

    private func write(near: CVPixelBuffer, far: CVPixelBuffer?, sampleFrame: Int) {
        if current == nil {
            let index = nextSegmentIndex
            nextSegmentIndex += 1
            let nearName = String(format: "proxies/near-%05d.mp4", index)
            guard let nearWriter = try? SegmentWriter(url: folder.appendingPathComponent(nearName),
                                                      width: 960, height: 540, bitRate: 4_000_000)
            else { return }
            // Without a far file the segment is still good: the finisher
            // fills its far band from the master.
            let farWriter = scaler.farRegion.flatMap { region in
                try? SegmentWriter(url: folder.appendingPathComponent(String(format: "proxies/far-%05d.mp4", index)),
                                   width: region.width, height: region.height,
                                   bitRate: Self.farBitRate(width: region.width, height: region.height))
            }
            current = (index, sampleFrame, 0, nearWriter, farWriter)
        }
        guard var segment = current else { return }
        let time = CMTime(value: CMTimeValue(segment.count), timescale: 15)
        segment.near.append(near, at: time)
        if let far, let writer = segment.far { writer.append(far, at: time) }
        segment.count += 1
        current = segment
        if segment.count == Self.samplesPerSegment { closeSegment() }
    }

    private func closeSegment() {
        guard let segment = current else { return }
        current = nil
        let record = MatchManifest.Segment(
            index: segment.index, firstSourceFrame: segment.firstSourceFrame, count: segment.count,
            nearFile: String(format: "proxies/near-%05d.mp4", segment.index), farFile: nil)
        let callback = onSegment
        let previous = pendingFinishes.last
        pendingFinishes.append(Task {
            await previous?.value      // hand segments on in timeline order
            var done = record
            let wroteNear = await segment.near.finish()
            if let far = segment.far, await far.finish() { done.farFile = String(format: "proxies/far-%05d.mp4", segment.index) }
            if wroteNear { await callback?(done) }
        })
    }

    /// 5 Mbps for the 4K band (~1152x320), less for smaller bands; at least 1 Mbps.
    static func farBitRate(width: Int, height: Int) -> Int {
        max(1_000_000, Int(5_000_000 * Double(width * height) / Double(1152 * 320)))
    }
}

/// One H.264 file of BGRA frames at fixed timestamps.
final class SegmentWriter {
    private let writer: AVAssetWriter
    private let input: AVAssetWriterInput
    private let adaptor: AVAssetWriterInputPixelBufferAdaptor

    init(url: URL, width: Int, height: Int, bitRate: Int) throws {
        writer = try AVAssetWriter(outputURL: url, fileType: .mp4)
        input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: bitRate,
                                              AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel],
        ])
        input.expectsMediaDataInRealTime = true
        adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: nil)
        writer.add(input)
        guard writer.startWriting() else { throw writer.error ?? CocoaError(.fileWriteUnknown) }
        writer.startSession(atSourceTime: .zero)
    }

    var isHealthy: Bool { writer.status != .failed }

    func append(_ frame: CVPixelBuffer, at time: CMTime) {
        // Real-time input on the capture queue: wait at most ~10 ms for a busy
        // encoder, then drop the sample (the reader matches frames to samples
        // by timestamp, so a drop leaves one sample empty, nothing shifts).
        var waited = 0
        while !input.isReadyForMoreMediaData && waited < 10 { usleep(1000); waited += 1 }
        if input.isReadyForMoreMediaData { adaptor.append(frame, withPresentationTime: time) }
    }

    /// Returns whether the file was written completely.
    func finish() async -> Bool {
        guard writer.status == .writing else { return false }
        input.markAsFinished()
        await writer.finishWriting()
        return writer.status == .completed
    }
}
