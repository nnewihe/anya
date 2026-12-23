// AppSettings.swift
//
// The user's choices on the Settings screen, kept in UserDefaults:
//   courtTiming   tap the court corners before recording (the match is
//                 analysed live) or after Stop (on a recorded frame)
//   resolution    what the camera records: 4K or 1080p, both 30 fps
// A match takes both when it is created; changing them later never touches
// a match already started.
import AVFoundation
import Foundation

enum CourtTiming: String, CaseIterable, Identifiable {
    case before, after
    var id: String { rawValue }
}

enum CaptureResolution: String, CaseIterable, Identifiable {
    case uhd4k, fhd1080
    var id: String { rawValue }

    var width: Int { self == .uhd4k ? 3840 : 1920 }
    var height: Int { self == .uhd4k ? 2160 : 1080 }
    var preset: AVCaptureSession.Preset { self == .uhd4k ? .hd4K3840x2160 : .hd1920x1080 }
    var label: String { self == .uhd4k ? "4K" : "1080p" }

    /// The master's HEVC bit rate: ~11 GB an hour at 4K, ~4.5 at 1080p (the 15 Hz proxies add ~2-4 more).
    var masterBitRate: Int { self == .uhd4k ? 25_000_000 : 10_000_000 }

    /// About what a match takes an hour, master plus proxies, in GB.
    var gigabytesPerHour: Int { self == .uhd4k ? 15 : 8 }

    /// The resolution of a recording `width` pixels wide (4K for anything larger than 1080p).
    static func of(width: Int) -> CaptureResolution { width > 1920 ? .uhd4k : .fhd1080 }
}

@MainActor
final class AppSettings: ObservableObject {
    static let courtTimingKey = "courtTiming"
    static let resolutionKey = "resolution"

    private let defaults: UserDefaults

    @Published var courtTiming: CourtTiming {
        didSet { defaults.set(courtTiming.rawValue, forKey: Self.courtTimingKey) }
    }
    @Published var resolution: CaptureResolution {
        didSet { defaults.set(resolution.rawValue, forKey: Self.resolutionKey) }
    }

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        courtTiming = defaults.string(forKey: Self.courtTimingKey).flatMap(CourtTiming.init(rawValue:)) ?? .before
        resolution = defaults.string(forKey: Self.resolutionKey).flatMap(CaptureResolution.init(rawValue:)) ?? .uhd4k
    }
}
