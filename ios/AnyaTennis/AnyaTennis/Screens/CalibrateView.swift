// CalibrateView.swift
//
// Settings "Mark the court: before recording". Aim the camera, then tap the
// four corners of the SINGLES court on the live preview -- near-left,
// near-right, far-right, far-left -- and drag a corner to fine-tune it. The
// preview frame at Start becomes the camera track's reference, and with the
// court known the far pass and camera track run while recording, so the reel
// is ready seconds after Stop.
import Anya2Engine
import CoreMedia
import CoreVideo
import SwiftUI

struct CalibrateView: View {
    @EnvironmentObject private var model: AppModel
    @State private var corners: [CGPoint] = []          // analysis px (960x540)
    @State private var preview: PreviewView?
    @State private var latestFrame = LatestFrame()
    @State private var dragging: Int?
    @State private var working = false

    private static let names = ["near-left", "near-right", "far-right", "far-left"]

    var body: some View {
        ZStack {
            CameraPreview(session: model.camera.session) { preview = $0 }
                .ignoresSafeArea()
                .gesture(DragGesture(minimumDistance: 0)
                    .onChanged { drag($0) }
                    .onEnded { endDrag($0) })
            CourtOverlay(corners: corners, toScreen: { preview?.screenPoint(from: $0) })
                .ignoresSafeArea()
            VStack {
                HStack(alignment: .top) {
                    CircleIconButton(systemImage: "xmark") { model.showHome() }
                    Spacer()
                    VStack(spacing: 8) {
                        Text(instruction).font(.headline)
                        HStack(spacing: 6) {
                            ForEach(0..<4, id: \.self) { i in
                                Capsule().fill(i < corners.count ? Theme.court : Color.white.opacity(0.25))
                                    .frame(width: i == corners.count ? 22 : 12, height: 6)
                            }
                        }
                        .animation(.spring(response: 0.3), value: corners.count)
                    }
                    .padding(.horizontal, 18).padding(.vertical, 10)
                    .glass(RoundedRectangle(cornerRadius: 18, style: .continuous))
                    Spacer()
                    CircleIconButton(systemImage: "arrow.counterclockwise") { corners.removeAll() }
                        .disabled(corners.isEmpty)
                        .opacity(corners.isEmpty ? 0.4 : 1)
                }
                Spacer()
                Button {
                    Task { await confirm() }
                } label: {
                    Label("Start recording", systemImage: "record.circle")
                }
                .buttonStyle(.primary(Theme.record, large: true))
                .disabled(corners.count < 4 || working)
                .shadow(color: .black.opacity(0.4), radius: 12, y: 4)
            }
            .padding()
        }
        .onAppear { model.camera.setHandlers(video: { [latestFrame] in latestFrame.keep($0) }, audio: nil) }
        .onDisappear { if model.current?.isRecording != true { model.camera.setHandlers(video: nil, audio: nil) } }
    }

    private var instruction: String {
        corners.count < 4 ? "Tap the \(Self.names[corners.count]) corner of the singles court"
                          : "Drag a corner to adjust, then start recording"
    }

    private func drag(_ value: DragGesture.Value) {
        guard let preview else { return }
        if dragging == nil {
            // Start dragging an existing corner if the touch is on it.
            let screen = corners.map { preview.screenPoint(from: $0) }
            dragging = screen.firstIndex { hypot($0.x - value.startLocation.x, $0.y - value.startLocation.y) < 30 } ?? -1
        }
        if let index = dragging, index >= 0 { corners[index] = clamp(preview.analysisPoint(from: value.location)) }
    }

    private func endDrag(_ value: DragGesture.Value) {
        defer { dragging = nil }
        guard let preview, dragging == -1, corners.count < 4 else { return }
        corners.append(clamp(preview.analysisPoint(from: value.location)))
    }

    private func clamp(_ p: CGPoint) -> CGPoint { CGPoint(x: min(max(p.x, 0), 959), y: min(max(p.y, 0), 539)) }

    private func confirm() async {
        working = true
        defer { working = false }
        guard let frame = latestFrame.take(), let near = FrameScaler().near(frame) else {
            model.error = "No picture from the camera yet."
            return
        }
        model.camera.setHandlers(video: nil, audio: nil)
        await model.startMatch(court: (corners, near))
    }
}

/// The tapped court quad and its corner handles, drawn over a picture.
/// `toScreen`: analysis pixel -> screen point (nil until the picture is laid out).
struct CourtOverlay: View {
    let corners: [CGPoint]
    let toScreen: (CGPoint) -> CGPoint?
    var handles = true

    private static let names = ["near-left", "near-right", "far-right", "far-left"]

    var body: some View {
        Canvas { context, _ in
            let points = corners.compactMap(toScreen)
            guard !points.isEmpty, points.count == corners.count else { return }
            var path = Path()
            path.addLines(points)
            if points.count == 4 {
                path.closeSubpath()
                context.fill(path, with: .color(Theme.court.opacity(handles ? 0.12 : 0.06)))
            }
            context.stroke(path, with: .color(Theme.court.opacity(handles ? 1 : 0.7)), lineWidth: 2)
            guard handles else { return }
            for (i, point) in points.enumerated() {
                let handle = CGRect(x: point.x - 10, y: point.y - 10, width: 20, height: 20)
                context.fill(Path(ellipseIn: handle), with: .color(.black.opacity(0.35)))
                context.stroke(Path(ellipseIn: handle), with: .color(Theme.court), lineWidth: 2.5)
                context.fill(Path(ellipseIn: handle.insetBy(dx: 7, dy: 7)), with: .color(Theme.court))
                context.draw(Text(Self.names[i]).font(.caption.weight(.semibold)).foregroundColor(Theme.court),
                             at: CGPoint(x: point.x, y: point.y - 22))
            }
        }
        .allowsHitTesting(false)
    }
}

/// The most recent camera frame (one only, so the capture pool never starves).
final class LatestFrame: @unchecked Sendable {
    private let lock = NSLock()
    private var frame: CVPixelBuffer?
    func keep(_ sample: CMSampleBuffer) {
        lock.withLock { frame = CMSampleBufferGetImageBuffer(sample) }
    }
    func take() -> CVPixelBuffer? { lock.withLock { frame } }
}
