// CourtTapView.swift
//
// After Stop: tap the four corners of the SINGLES court on a frame of the
// recording -- near-left, near-right, far-right, far-left -- and drag a
// corner to fine-tune it. Done here rather than before recording because,
// once the phone is up on a tripod or the fence, its screen is out of reach.
//
// The frame comes from the middle of the match by default; the scrubber picks
// another (one where nobody stands on a corner). The chosen frame becomes the
// camera track's reference, so the court follows the camera if it was nudged.
import AVFoundation
import SwiftUI

struct CourtTapView: View {
    @EnvironmentObject private var model: AppModel
    @State private var corners: [CGPoint] = []          // analysis px (960x540)
    @State private var dragging: Int?
    @State private var working = false
    @State private var segmentIndex = 0
    @State private var scrub = 0.0
    @State private var frame: (sample: Int, pixels: CVPixelBuffer)?
    @State private var image: UIImage?

    private static let names = ["near-left", "near-right", "far-right", "far-left"]

    private var manifest: MatchManifest? { model.current?.manifest }
    private var segments: [MatchManifest.Segment] { manifest.map(RecordedFrames.segments(of:)) ?? [] }

    var body: some View {
        GeometryReader { geo in
            let rect = Self.fit(in: geo.size)
            ZStack(alignment: .topLeading) {
                Theme.background
                if let image {
                    Image(uiImage: image).resizable()
                        .frame(width: rect.width, height: rect.height)
                        .position(x: rect.midX, y: rect.midY)
                } else {
                    ProgressView().tint(.white).position(x: rect.midX, y: rect.midY)
                }
                overlay(rect)
                Color.clear.contentShape(Rectangle())
                    .gesture(DragGesture(minimumDistance: 0)
                        .onChanged { drag($0, rect) }
                        .onEnded { endDrag($0, rect) })
                controls
            }
        }
        .ignoresSafeArea()
        .task {
            let middle = max(0, segments.count / 2)
            segmentIndex = middle
            scrub = Double(middle)
            await load(middle)
        }
        .onChange(of: scrub) { value in
            let index = Int(value.rounded())
            guard index != segmentIndex else { return }
            segmentIndex = index
            Task { await load(index) }
        }
    }

    // ── controls ──────────────────────────────────────────────────────────

    private var controls: some View {
        VStack(spacing: 12) {
            HStack(alignment: .top) {
                CircleIconButton(systemImage: "chevron.left") { model.showMatches() }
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
                    if let problem = manifest?.lastError, manifest?.state == .needsCourt {
                        Text(problem).font(.footnote).foregroundStyle(Theme.warning).multilineTextAlignment(.center)
                            .frame(maxWidth: 420)
                    }
                }
                .padding(.horizontal, 18).padding(.vertical, 10)
                .glass(RoundedRectangle(cornerRadius: 18, style: .continuous))
                Spacer()
                CircleIconButton(systemImage: "arrow.counterclockwise") { corners.removeAll() }
                    .disabled(corners.isEmpty)
                    .opacity(corners.isEmpty ? 0.4 : 1)
            }
            Spacer()
            HStack(spacing: 16) {
                if segments.count > 1 {
                    HStack(spacing: 12) {
                        Image(systemName: "film").foregroundStyle(.secondary)
                        Slider(value: $scrub, in: 0...Double(segments.count - 1), step: 1)
                            .tint(Theme.court)
                        Text(time).font(.callout.weight(.medium)).monospacedDigit().frame(minWidth: 64)
                    }
                    .padding(.horizontal, 16).padding(.vertical, 10)
                    .glass(Capsule())
                    .frame(maxWidth: 460)
                }
                Spacer()
                Button {
                    Task { await confirm() }
                } label: {
                    Label("Make the reel", systemImage: "film.stack")
                }
                .buttonStyle(.primary(Theme.accent, large: true))
                .disabled(corners.count < 4 || frame == nil || working)
                .shadow(color: .black.opacity(0.4), radius: 12, y: 4)
            }
        }
        .padding(.horizontal, 24)
        .padding(.vertical, 18)
    }

    private var instruction: String {
        corners.count < 4 ? "Tap the \(Self.names[corners.count]) corner of the singles court"
                          : "Drag a corner to adjust, then make the reel"
    }

    private var time: String {
        guard let manifest, segments.indices.contains(segmentIndex) else { return "" }
        let seconds = Int(Double(segments[segmentIndex].firstSourceFrame) / manifest.sourceFPS)
        return seconds >= 3600 ? String(format: "%d:%02d:%02d", seconds / 3600, seconds / 60 % 60, seconds % 60)
                               : String(format: "%d:%02d", seconds / 60, seconds % 60)
    }

    // ── the court ─────────────────────────────────────────────────────────

    /// The tapped quad and its corner handles.
    private func overlay(_ rect: CGRect) -> some View {
        Canvas { context, _ in
            guard !corners.isEmpty else { return }
            let points = corners.map { Self.screen($0, rect) }
            var path = Path()
            path.addLines(points)
            if points.count == 4 {
                path.closeSubpath()
                context.fill(path, with: .color(Theme.court.opacity(0.12)))
            }
            context.stroke(path, with: .color(Theme.court), lineWidth: 2)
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

    private func drag(_ value: DragGesture.Value, _ rect: CGRect) {
        if dragging == nil {
            // Start dragging an existing corner if the touch is on it.
            let screen = corners.map { Self.screen($0, rect) }
            dragging = screen.firstIndex { hypot($0.x - value.startLocation.x, $0.y - value.startLocation.y) < 30 } ?? -1
        }
        if let index = dragging, index >= 0 { corners[index] = Self.analysis(value.location, rect) }
    }

    private func endDrag(_ value: DragGesture.Value, _ rect: CGRect) {
        defer { dragging = nil }
        guard dragging == -1, corners.count < 4, rect.contains(value.location) else { return }
        corners.append(Self.analysis(value.location, rect))
    }

    /// Where the 960x540 frame sits on screen: as large as fits, centred.
    private static func fit(in size: CGSize) -> CGRect {
        let scale = min(size.width / 960, size.height / 540)
        let width = 960 * scale, height = 540 * scale
        return CGRect(x: (size.width - width) / 2, y: (size.height - height) / 2, width: width, height: height)
    }

    private static func screen(_ p: CGPoint, _ rect: CGRect) -> CGPoint {
        CGPoint(x: rect.minX + p.x / 960 * rect.width, y: rect.minY + p.y / 540 * rect.height)
    }

    private static func analysis(_ p: CGPoint, _ rect: CGRect) -> CGPoint {
        CGPoint(x: min(max((p.x - rect.minX) / rect.width * 960, 0), 959),
                y: min(max((p.y - rect.minY) / rect.height * 540, 0), 539))
    }

    // ── frames ────────────────────────────────────────────────────────────

    private func load(_ index: Int) async {
        guard let manifest, segments.indices.contains(index) else { return }
        guard let loaded = try? await RecordedFrames.firstFrame(of: manifest, segment: segments[index]) else { return }
        guard index == segmentIndex else { return }   // the scrubber moved on meanwhile
        frame = loaded
        image = RecordedFrames.image(loaded.pixels)
    }

    private func confirm() async {
        guard let frame else { return }
        working = true
        defer { working = false }
        await model.setCourt(corners: corners, frame: frame.pixels, sample: frame.sample)
    }
}
