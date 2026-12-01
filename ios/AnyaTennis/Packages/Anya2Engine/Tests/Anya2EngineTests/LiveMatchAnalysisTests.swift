// LiveMatchAnalysisTests.swift
//
// The join of the pose clock and the camera clock (LiveMatchAnalysis): fed
// one sample at a time, with camera registrations arriving every few
// samples, its result must equal the batch pipeline run on the same
// detections with the same final camera track. Uses each corpus clip's
// own camera track (main's warps) as the registrations.
import Anya2Engine
@testable import Anya2Perception
import XCTest

final class LiveMatchAnalysisTests: XCTestCase {
    func testJoinedLiveEqualsBatch() throws {
        let model = try WalkingModel.bundled()
        var random = LiveAnalysisTests.SeededGenerator(state: 5)
        var noise = (0..<(960 * 540)).map { _ in UInt8(truncatingIfNeeded: random.next()) }
        for clip in try CorpusParityTests().corpusClips() {
            let near = clip.poseDetections("near"), far = clip.poseDetections("far")
            let corners = clip.meta.corners.map { (x: $0[0], y: $0[1]) }
            let reference = try noise.withUnsafeMutableBufferPointer {
                try CameraReference(calibrationFrame: GrayFrame(pixels: UnsafePointer($0.baseAddress!), width: 960,
                                                                height: 540, bytesPerRow: 960), courtCorners: corners)
            }
            let sourceFPS = near.fps * Double(near.stride)
            let live = LiveMatchAnalysis(reference: reference, referenceHomography: Homography(courtCorners: corners),
                                         sourceFPS: sourceFPS, walkingModel: model)
            XCTAssertEqual(live.poseStride, near.stride)
            let pythonTrack = clip.geometry.cameraTrack
            let total = min(near.samples, far.samples)
            for i in 0..<total {
                let frame = i * near.stride
                let rows = [Self.row(near, i), Self.row(far, i)]
                let warp: Homography?? = live.camera.isSampleFrame(frame)
                    ? .some(pythonTrack.warps[pythonTrack.sampleIndex(nearestTo: frame)]) : nil
                live.replay(PerceivedSample(near: rows[0], far: rows[1]), sourceFrame: frame, cameraWarp: warp)
            }
            let result = live.finish()
            let batch = runBatch(near: near, far: far,
                                 geometry: Geometry(referenceHomography: Homography(courtCorners: corners),
                                                    cameraTrack: live.geometry.cameraTrack),
                                 walkingModel: model)
            let name = clip.meta.clip
            XCTAssertEqual(result.live, batch.live, "\(name): live score")
            for (a, b) in [(result.nearServes, batch.nearServes), (result.farServes, batch.farServes),
                           (result.pointEnds, batch.pointEnds)] {
                XCTAssertEqual(a.map(\.t), b.map(\.t), "\(name): events")
            }
            XCTAssertEqual(result.reel.segments.map(\.start), batch.reel.segments.map(\.start), "\(name): segments")
            XCTAssertEqual(result.reel.segments.map(\.stop), batch.reel.segments.map(\.stop), "\(name): segments")
            XCTAssertTrue(live.finish().reel.segments.count == result.reel.segments.count, "finish is repeatable")
        }
    }

    /// One pass's people for sample `i`, as a PassRow.
    static func row(_ detections: PoseDetections, _ i: Int) -> PassRow {
        var row = PassRow()
        let people = min(detections.people, PerceiveRules.MAX_PERSONS)
        for p in 0..<people {
            let k = (i * detections.people + p)
            row.confidences[p] = detections.confidences[k]
            for j in 0..<4 { row.boxes[p * 4 + j] = detections.boxes[k * 4 + j] }
            for j in 0..<51 { row.keypoints[p * 51 + j] = detections.keypoints[k * 51 + j] }
        }
        return row
    }

    /// The court tapped after Stop: near people logged while recording, far
    /// people + camera logged by the finisher in random chunks -- killed
    /// mid-entry once and resumed by a fresh log -- then replayed through
    /// DeferredLog. Must give exactly the joined run's result.
    func testDeferredFarEqualsJoined() throws {
        let model = try WalkingModel.bundled()
        var random = LiveAnalysisTests.SeededGenerator(state: 11)
        var noise = (0..<(960 * 540)).map { _ in UInt8(truncatingIfNeeded: random.next()) }
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("deferred-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        for clip in try CorpusParityTests().corpusClips() {
            let near = clip.poseDetections("near"), far = clip.poseDetections("far")
            let corners = clip.meta.corners.map { (x: $0[0], y: $0[1]) }
            let sourceFPS = near.fps * Double(near.stride)
            func analysis() throws -> LiveMatchAnalysis {
                let reference = try noise.withUnsafeMutableBufferPointer {
                    try CameraReference(calibrationFrame: GrayFrame(pixels: UnsafePointer($0.baseAddress!), width: 960,
                                                                    height: 540, bytesPerRow: 960), courtCorners: corners)
                }
                return LiveMatchAnalysis(reference: reference, referenceHomography: Homography(courtCorners: corners),
                                         sourceFPS: sourceFPS, walkingModel: model)
            }
            let pythonTrack = clip.geometry.cameraTrack
            let total = min(near.samples, far.samples)
            let joined = try analysis()
            func warp(_ frame: Int) -> Homography?? {
                joined.camera.isSampleFrame(frame) ? .some(pythonTrack.warps[pythonTrack.sampleIndex(nearestTo: frame)]) : nil
            }
            for i in 0..<total {
                joined.replay(PerceivedSample(near: Self.row(near, i), far: Self.row(far, i)),
                              sourceFrame: i * near.stride, cameraWarp: warp(i * near.stride))
            }
            let expected = joined.finish()

            // While recording: near only.
            let name = clip.meta.clip
            let nearLog = PerceptionLog(url: folder.appendingPathComponent("\(name)-near.log"))
            try nearLog.append((0..<total).map {
                LoggedSample(sourceFrame: $0 * near.stride, cameraWarp: nil,
                             perceived: PerceivedSample(near: Self.row(near, $0), far: PassRow()))
            })
            // After the taps: far + camera, in random chunks, torn once by a kill.
            let finishURL = folder.appendingPathComponent("\(name)-finish.log")
            var finishLog = PerceptionLog(url: finishURL)
            let killAt = total / 2 + Int(random.next() % UInt64(max(1, total / 4)))
            var i = 0
            while i < total {
                let chunk = min(total - i, 1 + Int(random.next() % 40))
                if i <= killAt && killAt < i + chunk {
                    let entry = LoggedSample(sourceFrame: i * near.stride, cameraWarp: warp(i * near.stride),
                                             perceived: PerceivedSample(near: PassRow(), far: Self.row(far, i)))
                    var bytes = Data()
                    PerceptionLog.encode(entry, into: &bytes)
                    let handle = try FileHandle(forWritingTo: finishURL)
                    try handle.seekToEnd()
                    try handle.write(contentsOf: bytes.prefix(bytes.count / 2))   // torn tail
                    try handle.close()
                    finishLog = PerceptionLog(url: finishURL)                      // the app restarts
                }
                try finishLog.append((i..<(i + chunk)).map {
                    LoggedSample(sourceFrame: $0 * near.stride, cameraWarp: warp($0 * near.stride),
                                 perceived: PerceivedSample(near: PassRow(), far: Self.row(far, $0)))
                }, sync: false)
                i += chunk
            }
            let deferred = try analysis()
            var merged = 0
            DeferredLog.readEach(near: nearLog, finish: PerceptionLog(url: finishURL)) {
                deferred.replay($0.perceived, sourceFrame: $0.sourceFrame, cameraWarp: $0.cameraWarp)
                merged += 1
            }
            XCTAssertEqual(merged, total, "\(name): merged entries")
            let result = deferred.finish()
            XCTAssertEqual(result.live, expected.live, "\(name): live score")
            for (a, b) in [(result.nearServes, expected.nearServes), (result.farServes, expected.farServes),
                           (result.pointEnds, expected.pointEnds)] {
                XCTAssertEqual(a.map(\.t), b.map(\.t), "\(name): events")
            }
            XCTAssertEqual(result.reel.segments.map(\.start), expected.reel.segments.map(\.start), "\(name): segments")
            XCTAssertEqual(result.reel.segments.map(\.stop), expected.reel.segments.map(\.stop), "\(name): segments")
        }
    }
}
