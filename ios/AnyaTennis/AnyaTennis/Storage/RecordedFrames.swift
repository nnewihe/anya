// RecordedFrames.swift
//
// Frames of a recorded match to tap the court on: the 960x540 analysis
// frames of the near proxy, decoded exactly as analysis reads them (BT.601),
// so the tapped frame can be the camera track's reference as it is.
import Anya2Perception
import CoreImage
import CoreVideo
import Foundation
import UIKit

enum RecordedFrames {
    /// The segments that can show a frame, in timeline order.
    static func segments(of manifest: MatchManifest) -> [MatchManifest.Segment] {
        manifest.segments.filter { $0.count > 0 }.sorted { $0.index < $1.index }
    }

    /// The first readable frame of `segment`: (its source frame, BGRA pixels).
    static func firstFrame(of manifest: MatchManifest, segment: MatchManifest.Segment) async throws
        -> (sample: Int, pixels: CVPixelBuffer)? {
        let stride = PerceiveRules.stride(sourceFPS: manifest.sourceFPS).stride
        let reader = try await ProxySegmentReader(url: MatchStore.folder(manifest.id).appendingPathComponent(segment.nearFile))
        guard let frame = reader.next(), frame.sample < segment.count else { return nil }
        return (segment.firstSourceFrame + frame.sample * stride, frame.pixels)
    }

    /// The recorded frame nearest source frame `wanted`.
    static func frame(of manifest: MatchManifest, near wanted: Int) async throws -> (sample: Int, pixels: CVPixelBuffer)? {
        let stride = PerceiveRules.stride(sourceFPS: manifest.sourceFPS).stride
        let all = segments(of: manifest)
        guard let segment = all.last(where: { $0.firstSourceFrame <= wanted }) ?? all.first else { return nil }
        let reader = try await ProxySegmentReader(url: MatchStore.folder(manifest.id).appendingPathComponent(segment.nearFile))
        var best: (sample: Int, pixels: CVPixelBuffer)?
        while let frame = reader.next(), frame.sample < segment.count {
            let sample = segment.firstSourceFrame + frame.sample * stride
            if best == nil || abs(sample - wanted) < abs(best!.sample - wanted) { best = (sample, frame.pixels) }
            if sample >= wanted { break }
        }
        return best
    }

    /// For display.
    static func image(_ pixels: CVPixelBuffer) -> UIImage? {
        let image = CIImage(cvPixelBuffer: pixels)
        guard let cgImage = CIContext().createCGImage(image, from: image.extent) else { return nil }
        return UIImage(cgImage: cgImage)
    }
}
