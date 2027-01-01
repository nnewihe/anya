// SettingsView.swift
//
// From the gear on Home. The account (AccountSection.swift), then two choices, each applying to the next new match:
//   Mark the court      before recording (analysed live) or after Stop
//   Recording quality   4K or 1080p (only what this phone's camera can do)
import SwiftUI

struct SettingsView: View {
    @EnvironmentObject private var model: AppModel
    @State private var supported: [CaptureResolution] = CaptureResolution.allCases

    var body: some View {
        SettingsForm(settings: model.settings, supported: supported) { model.showHome() }
            .task { supported = await Task.detached { CameraSession.supported() }.value }
    }
}

private struct SettingsForm: View {
    @ObservedObject var settings: AppSettings
    let supported: [CaptureResolution]
    let close: () -> Void

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 26) {
                HStack(spacing: 14) {
                    CircleIconButton(systemImage: "chevron.left", action: close)
                    Text("Settings").font(Theme.display(30, .heavy))
                    Spacer()
                }
                AccountSection()
                HStack(alignment: .top, spacing: 20) {
                    section("Mark the court", footnote: "Applies to the next match you start.") {
                        ForEach(CourtTiming.allCases) { timing in
                            OptionRow(title: Self.title(timing), detail: Self.detail(timing),
                                      systemImage: timing == .before ? "hand.tap" : "film",
                                      selected: settings.courtTiming == timing) { settings.courtTiming = timing }
                        }
                    }
                    section("Recording quality", footnote: "30 frames a second either way.") {
                        ForEach(CaptureResolution.allCases) { resolution in
                            let available = supported.contains(resolution)
                            OptionRow(title: resolution.label + (resolution == .uhd4k ? " (recommended)" : ""),
                                      detail: available ? Self.detail(resolution) : "Not supported on this phone",
                                      systemImage: "video", selected: settings.resolution == resolution) {
                                settings.resolution = resolution
                            }
                            .disabled(!available)
                            .opacity(available ? 1 : 0.45)
                        }
                    }
                }
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 16)
        }
        .scrollIndicators(.hidden)
        .background(Theme.background.ignoresSafeArea())
    }

    private func section<Content: View>(_ title: String, footnote: String,
                                        @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            SectionLabel(title)
            VStack(spacing: 10) { content() }
            Text(footnote).font(.footnote).foregroundStyle(.secondary)
        }
        .card()
        .frame(maxWidth: .infinity, alignment: .top)
    }

    static func title(_ timing: CourtTiming) -> String {
        timing == .before ? "Before recording" : "After recording"
    }

    static func detail(_ timing: CourtTiming) -> String {
        switch timing {
        case .before:
            "Tap the court corners before you start. The match is analysed while you play, so the reel is "
                + "ready seconds after Stop. Uses more battery and heat while recording."
        case .after:
            "Start recording straight away. You tap the court corners after Stop, then the analysis finishes."
        }
    }

    static func detail(_ resolution: CaptureResolution) -> String {
        switch resolution {
        case .uhd4k: "Best for spotting the far player. About \(resolution.gigabytesPerHour) GB an hour."
        case .fhd1080: "About half the storage (\(resolution.gigabytesPerHour) GB an hour). The far player is harder to track."
        }
    }
}

/// One choice: a radio mark, a title and what it means.
private struct OptionRow: View {
    let title: String
    let detail: String
    let systemImage: String
    let selected: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(alignment: .top, spacing: 14) {
                Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                    .font(.title3)
                    .foregroundStyle(selected ? Theme.accent : Color.secondary)
                VStack(alignment: .leading, spacing: 4) {
                    Label(title, systemImage: systemImage).font(.headline)
                    Text(detail).font(.subheadline).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 0)
            }
            .padding(14)
            .background((selected ? Theme.accent.opacity(0.14) : Color.white.opacity(0.05)),
                        in: RoundedRectangle(cornerRadius: Theme.smallRadius, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: Theme.smallRadius, style: .continuous)
                .stroke(selected ? Theme.accent.opacity(0.6) : Color.clear))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}
