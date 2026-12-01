// FrameScaler.swift
//
// The picture analysis needs from each 4K camera frame, made on the GPU: the
// whole frame at 960x540 (the analysis frame, like _proxy540.mp4), as BGRA,
// the layout the H.264 writer takes. The far band is NOT cut here any more:
// the court is tapped after Stop, so the finisher crops it from the master.
import CoreImage
import CoreVideo
import Foundation

final class FrameScaler {
    private let context = CIContext(options: [.workingColorSpace: NSNull(), .cacheIntermediates: false])
    private var nearPool: CVPixelBufferPool?

    init() {
        nearPool = Self.pool(width: 960, height: 540)
    }

    /// The 960x540 frame. Lanczos, so the 4x downscale does not alias the
    /// court lines camera registration matches on.
    func near(_ frame: CVPixelBuffer) -> CVPixelBuffer? {
        let image = CIImage(cvPixelBuffer: frame)
        let scale = 960.0 / image.extent.width
        let scaled = image.applyingFilter("CILanczosScaleTransform",
                                          parameters: [kCIInputScaleKey: scale, kCIInputAspectRatioKey: 1.0])
        return render(scaled, from: nearPool, width: 960, height: 540)
    }

    private func render(_ image: CIImage, from pool: CVPixelBufferPool?, width: Int, height: Int) -> CVPixelBuffer? {
        guard let pool else { return nil }
        var output: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, pool, &output)
        guard let output else { return nil }
        context.render(image, to: output, bounds: CGRect(x: 0, y: 0, width: width, height: height), colorSpace: nil)
        return output
    }

    private static func pool(width: Int, height: Int) -> CVPixelBufferPool? {
        var pool: CVPixelBufferPool?
        CVPixelBufferPoolCreate(nil, [kCVPixelBufferPoolMinimumBufferCountKey: 6] as CFDictionary, [
            kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey: width, kCVPixelBufferHeightKey: height,
            kCVPixelBufferIOSurfacePropertiesKey: [:],
        ] as CFDictionary, &pool)
        return pool
    }
}
