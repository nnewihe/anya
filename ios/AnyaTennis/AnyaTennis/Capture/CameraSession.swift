// CameraSession.swift
//
// The back wide camera at 30 fps -- 4K or 1080p, as Settings says -- plus the
// microphone, handing every frame and audio buffer to `onVideo` / `onAudio`
// on one serial queue.
//
// Set up for measurement, not for pretty video:
//   - stabilisation OFF: it crops and shifts the picture frame to frame,
//     which would move the court under the tapped corners
//   - zoom 1x on the wide lens, never the ultra-wide (different geometry)
//   - late frames are NOT discarded: the master recording must have every
//     frame, and the analysis clock counts them
//   - the UI is locked to landscape-right, the sensor's own orientation, so
//     buffers need no rotation and preview points map straight to pixels
import AVFoundation
import UIKit

final class CameraSession: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate,
                           AVCaptureAudioDataOutputSampleBufferDelegate {
    static let fps = 30.0

    /// What the session records; set by `configure(resolution:)`.
    private(set) var resolution: CaptureResolution = .uhd4k

    let session = AVCaptureSession()
    let queue = DispatchQueue(label: "anya.capture", qos: .userInitiated)
    var onVideo: ((CMSampleBuffer) -> Void)?
    var onAudio: ((CMSampleBuffer) -> Void)?

    private let videoOutput = AVCaptureVideoDataOutput()
    private let audioOutput = AVCaptureAudioDataOutput()
    private var configured = false

    enum SetupError: LocalizedError {
        case cameraPermission, noCamera, unsupported(CaptureResolution)
        var errorDescription: String? {
            switch self {
            case .cameraPermission: "Anya needs the camera to record the match. Allow it in Settings."
            case .noCamera: "No back camera found."
            case .unsupported(let resolution): "This iPhone cannot record \(resolution.label) at 30 fps. Pick another quality in Settings."
            }
        }
    }

    static func requestPermissions() async -> Bool {
        let video: Bool
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: video = true
        case .notDetermined: video = await AVCaptureDevice.requestAccess(for: .video)
        default: video = false
        }
        // The microphone is optional: without it the recording is silent.
        if AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined {
            _ = await AVCaptureDevice.requestAccess(for: .audio)
        }
        return video
    }

    /// The resolutions this phone's back wide camera can record at 30 fps.
    static func supported() -> [CaptureResolution] {
        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else { return [] }
        return CaptureResolution.allCases.filter { resolution in
            camera.formats.contains { format in
                let size = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
                return Int(size.width) == resolution.width && Int(size.height) == resolution.height
                    && format.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= fps }
            }
        }
    }

    /// Set the session up to record at `resolution`. Once configured, a
    /// different resolution only swaps the preset.
    func configure(resolution: CaptureResolution) throws {
        guard !configured else {
            guard resolution != self.resolution else { return }
            guard session.canSetSessionPreset(resolution.preset) else { throw SetupError.unsupported(resolution) }
            session.beginConfiguration()
            session.sessionPreset = resolution.preset
            session.commitConfiguration()
            // A preset change resets the frame rate to the format's default.
            if let camera = (session.inputs.first { ($0 as? AVCaptureDeviceInput)?.device.hasMediaType(.video) == true }
                             as? AVCaptureDeviceInput)?.device {
                try Self.lockFrameRate(camera)
            }
            self.resolution = resolution
            return
        }
        guard AVCaptureDevice.authorizationStatus(for: .video) == .authorized else { throw SetupError.cameraPermission }
        guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            throw SetupError.noCamera
        }
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        guard session.canSetSessionPreset(resolution.preset) else { throw SetupError.unsupported(resolution) }
        session.sessionPreset = resolution.preset
        self.resolution = resolution
        let input = try AVCaptureDeviceInput(device: camera)
        guard session.canAddInput(input) else { throw SetupError.noCamera }
        session.addInput(input)

        try Self.lockFrameRate(camera)

        videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String:
                                        kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
        videoOutput.alwaysDiscardsLateVideoFrames = false
        videoOutput.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(videoOutput) else { throw SetupError.noCamera }
        session.addOutput(videoOutput)
        if let connection = videoOutput.connection(with: .video) {
            if connection.isVideoStabilizationSupported { connection.preferredVideoStabilizationMode = .off }
            connection.useSensorOrientation()
        }

        if AVCaptureDevice.authorizationStatus(for: .audio) == .authorized,
           let microphone = AVCaptureDevice.default(for: .audio),
           let audioInput = try? AVCaptureDeviceInput(device: microphone),
           session.canAddInput(audioInput), session.canAddOutput(audioOutput) {
            session.addInput(audioInput)
            audioOutput.setSampleBufferDelegate(self, queue: queue)
            session.addOutput(audioOutput)
        }
        configured = true
    }

    /// 30 fps exactly, zoom 1x.
    private static func lockFrameRate(_ camera: AVCaptureDevice) throws {
        try camera.lockForConfiguration()
        camera.activeVideoMinFrameDuration = CMTime(value: 1, timescale: CMTimeScale(fps))
        camera.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: CMTimeScale(fps))
        camera.videoZoomFactor = 1
        camera.unlockForConfiguration()
    }

    /// Set the frame handlers on the capture queue, so a frame in flight
    /// never sees them half-changed. Returns once the switch is done.
    func setHandlers(video: ((CMSampleBuffer) -> Void)?, audio: ((CMSampleBuffer) -> Void)?) {
        queue.sync {
            onVideo = video
            onAudio = audio
        }
    }

    func start() { queue.async { [session] in if !session.isRunning { session.startRunning() } } }
    func stop() { queue.async { [session] in if session.isRunning { session.stopRunning() } } }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        if output === videoOutput { onVideo?(sampleBuffer) } else { onAudio?(sampleBuffer) }
    }
}

extension AVCaptureConnection {
    /// Landscape-right, the sensor's own orientation: buffers need no
    /// rotation. iOS 17 names it by angle; iOS 16 by orientation.
    func useSensorOrientation() {
        if #available(iOS 17.0, *) {
            if isVideoRotationAngleSupported(0) { videoRotationAngle = 0 }
        } else if isVideoOrientationSupported {
            videoOrientation = .landscapeRight
        }
    }
}
