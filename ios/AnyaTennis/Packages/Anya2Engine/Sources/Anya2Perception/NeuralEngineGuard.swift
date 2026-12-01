// NeuralEngineGuard.swift
//
// A Neural Engine fault in Core ML does not throw: on macOS 27.2.1 the old
// pose model's first Neural Engine prediction died with SIGTRAP inside
// libBNNS (README, "Neural Engine crash on OS 27"). No Swift `catch` sees
// that, so the guard works across launches instead:
//
//   before a model's FIRST Neural Engine prediction   write a marker file
//                                                      (OS build + pid)
//   when that prediction returns (or throws)           delete it
//   at the next launch, a marker left by another       that process died in
//   process under the SAME OS build                    the prediction: block
//                                                      the Neural Engine
//
// ComputeProfile then picks the GPU, which has never shown the fault. The
// block is keyed by the OS version string (which includes the build), so an
// OS update retries the Neural Engine. The user sees one crash, not one per
// analysis.
//
// A false block needs the app to be killed (force-quit, jetsam) during the
// first prediction's few milliseconds; it costs GPU speed until the next OS
// update, never a crash.
import Foundation

public final class NeuralEngineGuard {
    /// The app's guard: Application Support/AnyaComputeGuard, or
    /// $ANYA_ANE_GUARD_DIR (anya2-bench --ane-guard uses a scratch directory).
    public static let shared: NeuralEngineGuard = {
        let environment = ProcessInfo.processInfo.environment
        let directory = environment["ANYA_ANE_GUARD_DIR"].map { URL(fileURLWithPath: $0) }
            ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
                .appendingPathComponent("AnyaComputeGuard", isDirectory: true)
        return NeuralEngineGuard(directory: directory)
    }()

    public let directory: URL
    public let osVersion: String
    let processID: Int32

    public init(directory: URL,
                osVersion: String = ProcessInfo.processInfo.operatingSystemVersionString,
                processID: Int32 = ProcessInfo.processInfo.processIdentifier) {
        self.directory = directory
        self.osVersion = osVersion
        self.processID = processID
    }

    private var blockedFile: URL { directory.appendingPathComponent("blocked") }

    /// True when a first Neural Engine prediction under this OS build never
    /// returned. Promotes such a marker to a lasting block, and drops markers
    /// from other OS builds.
    public var isBlocked: Bool {
        let files = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        for file in files where file.lastPathComponent.hasPrefix("pending-") {
            let lines = ((try? String(contentsOf: file, encoding: .utf8)) ?? "").components(separatedBy: "\n")
            if lines.count >= 2, Int32(lines[1]) == processID { continue }   // ours, in flight
            if lines.first == osVersion { try? Data(osVersion.utf8).write(to: blockedFile, options: .atomic) }
            try? FileManager.default.removeItem(at: file)
        }
        return (try? String(contentsOf: blockedFile, encoding: .utf8)) == osVersion
    }

    /// Run a model's first Neural Engine prediction under a marker.
    public func firstPrediction<T>(_ body: () throws -> T) rethrows -> T {
        let marker = begin()
        defer { end(marker) }
        return try body()
    }

    /// Forget any block (tests; a user-facing "retry the Neural Engine").
    public func reset() {
        try? FileManager.default.removeItem(at: directory)
    }

    func begin() -> URL? {
        let marker = directory.appendingPathComponent("pending-" + UUID().uuidString)
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try Data("\(osVersion)\n\(processID)".utf8).write(to: marker, options: .atomic)
            return marker
        } catch {
            return nil   // can't mark: predict anyway, unguarded
        }
    }

    func end(_ marker: URL?) {
        if let marker { try? FileManager.default.removeItem(at: marker) }
    }
}
