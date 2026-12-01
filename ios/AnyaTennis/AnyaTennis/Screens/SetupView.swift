// SetupView.swift
//
// Before recording: aim the camera so the whole court is in the picture, then
// Start recording. Nothing to tap here -- the court corners are tapped after
// Stop, on a frame of the recording, when the phone is back in reach.
import SwiftUI

struct SetupView: View {
    @EnvironmentObject private var model: AppModel
    @State private var working = false

    var body: some View {
        ZStack {
            CameraPreview(session: model.camera.session) { _ in }
                .ignoresSafeArea()
            ThirdsGrid().ignoresSafeArea()
            VStack {
                HStack(alignment: .top) {
                    CircleIconButton(systemImage: "xmark") { model.showHome() }
                    Spacer()
                    VStack(spacing: 4) {
                        Text("Get the whole court in the picture").font(.headline)
                        Text("Both baselines and all four singles corners. You'll tap the corners after the match.")
                            .font(.subheadline).foregroundStyle(.secondary).multilineTextAlignment(.center)
                    }
                    .frame(maxWidth: 460)
                    .padding(.horizontal, 18).padding(.vertical, 10)
                    .glass(RoundedRectangle(cornerRadius: 18, style: .continuous))
                    Spacer()
                    Color.clear.frame(width: 40, height: 40)
                }
                Spacer()
                Button {
                    working = true
                    Task { await model.startMatch(); working = false }
                } label: {
                    Label("Start recording", systemImage: "record.circle")
                }
                .buttonStyle(.primary(Theme.record, large: true))
                .disabled(working)
                .shadow(color: .black.opacity(0.4), radius: 12, y: 4)
            }
            .padding()
        }
    }
}

/// Faint rule-of-thirds lines, to level the camera against the baseline.
private struct ThirdsGrid: View {
    var body: some View {
        Canvas { context, size in
            var path = Path()
            for i in 1...2 {
                let x = size.width * CGFloat(i) / 3, y = size.height * CGFloat(i) / 3
                path.move(to: CGPoint(x: x, y: 0)); path.addLine(to: CGPoint(x: x, y: size.height))
                path.move(to: CGPoint(x: 0, y: y)); path.addLine(to: CGPoint(x: size.width, y: y))
            }
            context.stroke(path, with: .color(.white.opacity(0.22)), lineWidth: 1)
        }
        .allowsHitTesting(false)
    }
}
