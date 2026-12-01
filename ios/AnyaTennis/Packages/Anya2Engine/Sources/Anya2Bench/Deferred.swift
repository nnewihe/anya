// Deferred.swift -- `anya2-bench deferred MATCH_DIR MODEL.mlpackage [SAMPLES=300]`
//
// What tapping the court AFTER Stop costs. While recording, only the near
// pass runs; after the taps, per pose sample, the finisher must:
//
//   decode    the 4K master (every frame: HEVC is long-GOP), keeping every
//             pose-stride-th one, and crop the far band out of it as BT.601
//   far       the far pose pass on that crop
//   register  ORB camera registration, on every 3rd pose sample
//
// The near pass is timed too, for comparison with what runs live. All on the
// device's default compute (ComputeProfile.current), or the env var
// ANYA_COMPUTE = cpu | gpu | ane | all.
import Anya2Engine
import Anya2Perception
import AVFoundation
import CoreML
import Foundation

func runDeferredBench(_ arguments: [String]) throws {
    guard arguments.count >= 4 else {
        print("usage: anya2-bench deferred MATCH_DIR MODEL.mlpackage [SAMPLES=300]")
        exit(2)
    }
    let matchDir = URL(fileURLWithPath: arguments[2])
    let sampleLimit = arguments.count > 4 ? Int(arguments[4])! : 300

    struct Manifest: Decodable {
        struct Band: Decodable { let x1, y1, x2, y2: Int }
        struct Point: Decodable { let x, y: Double }
        struct Part: Decodable { let file: String; let firstSourceFrame, frameCount: Int }
        struct Segment: Decodable { let index, count, firstSourceFrame: Int; let nearFile: String }
        let sourceWidth, sourceHeight: Int
        let sourceFPS: Double
        let band: Band
        let courtCorners: [Point]
        let parts: [Part]
        let segments: [Segment]
    }
    let manifest = try JSONDecoder().decode(Manifest.self,
                                            from: Data(contentsOf: matchDir.appendingPathComponent("manifest.json")))
    let band = FarBand(x1: manifest.band.x1, y1: manifest.band.y1, x2: manifest.band.x2, y2: manifest.band.y2,
                       scaleX: Double(manifest.sourceWidth) / Double(Court.ANALYSIS_WIDTH),
                       scaleY: Double(manifest.sourceHeight) / Double(Court.ANALYSIS_HEIGHT))
    let stride = PerceiveRules.stride(sourceFPS: manifest.sourceFPS).stride
    let compiled = try MLModel.compileModel(at: URL(fileURLWithPath: arguments[3]))
    let units: MLComputeUnits? = ["cpu": .cpuOnly, "gpu": .cpuAndGPU, "ane": .cpuAndNeuralEngine, "all": .all][
        ProcessInfo.processInfo.environment["ANYA_COMPUTE"] ?? ""]
    print("\(units.map { "compute units \($0.rawValue) (ANYA_COMPUTE)" } ?? "\(ComputeProfile.current)"); far band \(band.encodedWidth)x\(band.encodedHeight); pose stride \(stride)")

    // ── decode: the master, every frame, cropping the band from every stride-th ──
    let farPass = FarPass(model: try PoseModel(compiledModelURL: compiled, computeUnits: units), band: band)
    let crop = farPass.alignedCrop
    guard let part = manifest.parts.first else { print("no parts"); exit(1) }
    let asset = AVURLAsset(url: matchDir.appendingPathComponent(part.file))
    let semaphore = DispatchSemaphore(value: 0)
    var track: AVAssetTrack?
    Task { track = try? await asset.loadTracks(withMediaType: .video).first; semaphore.signal() }
    semaphore.wait()
    guard let track else { throw CocoaError(.fileReadCorruptFile) }
    let reader = try AVAssetReader(asset: asset)
    let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange])
    output.alwaysCopiesSampleData = false
    reader.add(output)
    reader.startReading()
    var farFrames: [CVPixelBuffer] = []
    var decoded = 0
    var cropSeconds = 0.0
    let decodeStart = DispatchTime.now().uptimeNanoseconds
    while farFrames.count < sampleLimit, let sample = output.copyNextSampleBuffer() {
        guard let pixels = CMSampleBufferGetImageBuffer(sample) else { continue }
        defer { decoded += 1 }
        guard decoded % stride == 0 else { continue }
        let start = DispatchTime.now().uptimeNanoseconds
        farFrames.append(bgraBT601(fromVideoRangeYUV: pixels, region: crop.region))
        cropSeconds += Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
    }
    reader.cancelReading()
    let decodeSeconds = Double(DispatchTime.now().uptimeNanoseconds - decodeStart) / 1e9
    guard !farFrames.isEmpty else { print("no master frames decoded"); exit(1) }
    let decodeMs = decodeSeconds / Double(farFrames.count) * 1000
    print(String(format: "decode   %d master frames (%dx%d) in %.2f s = %.0f fps; per pose sample %.2f ms (band crop + BT.601 %.2f ms)",
                 decoded, manifest.sourceWidth, manifest.sourceHeight, decodeSeconds, Double(decoded) / decodeSeconds,
                 decodeMs, cropSeconds / Double(farFrames.count) * 1000))

    // ── far pass ──
    func time(_ label: String, _ count: Int, warmup: Int = 10, _ body: (Int) throws -> Void) rethrows -> Double {
        var times: [Double] = []
        for i in 0..<count {
            let start = DispatchTime.now().uptimeNanoseconds
            try autoreleasepool { try body(i) }
            if i >= warmup || count <= warmup { times.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6) }
        }
        let mean = times.reduce(0, +) / Double(times.count)
        print(String(format: "%-8@ %.2f ms/sample over %d samples", label as NSString, mean, times.count))
        return mean
    }
    let farMs = try time("far", farFrames.count) { i in _ = try farPass.people(in: farFrames[i], offset: crop.offset) }
    farFrames.removeAll()

    // ── near pass + registration, on the near proxy ──
    var nearFrames: [CVPixelBuffer] = []
    for segment in manifest.segments.sorted(by: { $0.index < $1.index }) where nearFrames.count < sampleLimit {
        let reader = try ProxyFrames(url: matchDir.appendingPathComponent(segment.nearFile))
        while nearFrames.count < sampleLimit, let frame = reader.next() { nearFrames.append(frame) }
    }
    let nearPass = NearPass(model: try PoseModel(compiledModelURL: compiled, computeUnits: units))
    let nearMs = try time("near", nearFrames.count) { i in _ = try nearPass.people(in: nearFrames[i]) }

    let grays = nearFrames.map { grayscale(of: $0) }
    let corners = manifest.courtCorners.map { (x: $0.x, y: $0.y) }
    let reference = try grays[grays.count / 2].pixels.withUnsafeBufferPointer {   // mid-match, as the taps will be
        try CameraReference(calibrationFrame: GrayFrame(pixels: $0.baseAddress!, width: 960, height: 540, bytesPerRow: 960),
                            courtCorners: corners)
    }
    let cameraStep = CameraRules.sampleStep(sourceFPS: manifest.sourceFPS) / stride   // pose samples per camera sample
    let cameraSamples = Swift.stride(from: 0, to: grays.count, by: max(1, cameraStep)).map { $0 }
    let registerMs = time("register", cameraSamples.count, warmup: 2) { i in
        grays[cameraSamples[i]].pixels.withUnsafeBufferPointer {
            _ = reference.register(GrayFrame(pixels: $0.baseAddress!, width: 960, height: 540, bytesPerRow: 960))
        }
    }

    // ── per minute of match ──
    let perSample = decodeMs + farMs + registerMs / Double(max(1, cameraStep))
    let samplesPerMinute = 60 * PerceiveRules.POSE_FPS
    print(String(format: """

        after the taps, per minute recorded (sequential): decode %.1f s + far %.1f s + register %.1f s = %.1f s
          with decode overlapped with pose: %.1f s  ->  a 60-minute match waits about %.1f min
        live near pass, for comparison: %.1f s per minute recorded
        """,
        decodeMs * samplesPerMinute / 1000, farMs * samplesPerMinute / 1000,
        registerMs / Double(max(1, cameraStep)) * samplesPerMinute / 1000, perSample * samplesPerMinute / 1000,
        max(decodeMs, farMs + registerMs / Double(max(1, cameraStep))) * samplesPerMinute / 1000,
        max(decodeMs, farMs + registerMs / Double(max(1, cameraStep))) * samplesPerMinute / 1000,
        nearMs * samplesPerMinute / 1000))
}

/// A proxy segment's frames as BT.601 BGRA, in order.
private final class ProxyFrames {
    private let reader: AVAssetReader
    private let output: AVAssetReaderTrackOutput

    init(url: URL) throws {
        let asset = AVURLAsset(url: url)
        let semaphore = DispatchSemaphore(value: 0)
        var track: AVAssetTrack?
        Task { track = try? await asset.loadTracks(withMediaType: .video).first; semaphore.signal() }
        semaphore.wait()
        guard let track else { throw CocoaError(.fileReadCorruptFile) }
        reader = try AVAssetReader(asset: asset)
        output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange])
        output.alwaysCopiesSampleData = false
        reader.add(output)
        reader.startReading()
    }

    func next() -> CVPixelBuffer? {
        while let sample = output.copyNextSampleBuffer() {
            if let pixels = CMSampleBufferGetImageBuffer(sample) { return bgraBT601(fromVideoRangeYUV: pixels) }
        }
        return nil
    }
}
