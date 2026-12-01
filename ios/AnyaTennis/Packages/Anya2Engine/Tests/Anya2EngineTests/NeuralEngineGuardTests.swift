// NeuralEngineGuardTests.swift
//
// The cross-launch Neural Engine crash guard. A real crash can't happen inside
// XCTest, so a "crashed" launch is a marker begun by another pid and never
// ended. The real crash, end to end: `anya2-bench --ane-guard MODEL`.
import CoreML
import Foundation
@testable import Anya2Perception
import XCTest

final class NeuralEngineGuardTests: XCTestCase {
    private var directory: URL!

    override func setUp() {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent("ane-guard-test-\(UUID().uuidString)")
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: directory)
    }

    private func launch(pid: Int32, os: String = "Version 27.2.1 (Build 26B131)") -> NeuralEngineGuard {
        NeuralEngineGuard(directory: directory, osVersion: os, processID: pid)
    }

    func testFreshInstallIsNotBlocked() {
        XCTAssertFalse(launch(pid: 1).isBlocked)
    }

    func testAPredictionThatReturnsLeavesNoBlock() throws {
        let first = launch(pid: 1)
        XCTAssertEqual(first.firstPrediction { 42 }, 42)
        struct Thrown: Error {}
        XCTAssertThrowsError(try first.firstPrediction { throw Thrown() })   // a Core ML error returns: not a crash
        XCTAssertFalse(launch(pid: 2).isBlocked)
    }

    func testAPredictionThatNeverReturnedBlocksTheNextLaunch() {
        _ = launch(pid: 1).begin()          // the process died here
        XCTAssertTrue(launch(pid: 2).isBlocked)
        XCTAssertTrue(launch(pid: 3).isBlocked, "the block outlives the marker")
    }

    func testOwnInFlightMarkerIsNotACrash() {
        let current = launch(pid: 1)
        let marker = current.begin()
        XCTAssertFalse(current.isBlocked)
        current.end(marker)
    }

    func testAnOSUpdateRetriesTheNeuralEngine() {
        _ = launch(pid: 1, os: "Version 27.2.1 (Build 26B131)").begin()
        XCTAssertTrue(launch(pid: 2, os: "Version 27.2.1 (Build 26B131)").isBlocked)
        XCTAssertFalse(launch(pid: 3, os: "Version 27.3 (Build 26C50)").isBlocked)
    }

    func testBlockedNeuralEngineFallsBackToGPU() {
        let blocked = ComputeProfile.choose(neuralEngine: (true, "Core ML lists a Neural Engine"),
                                            neuralEngineBlocked: true, hasMetalGPU: true)
        XCTAssertEqual(blocked.hardware, .gpu)
        XCTAssertEqual(blocked.computeUnits, .cpuAndGPU)
        XCTAssertTrue(blocked.reason.contains("crashed"))
        let healthy = ComputeProfile.choose(neuralEngine: (true, "Core ML lists a Neural Engine"),
                                            neuralEngineBlocked: false, hasMetalGPU: true)
        XCTAssertEqual(healthy.hardware, .neuralEngine)
        XCTAssertEqual(healthy.computeUnits, .all)
        let a11 = ComputeProfile.choose(neuralEngine: (false, "A11"), neuralEngineBlocked: false, hasMetalGPU: true)
        XCTAssertEqual(a11.hardware, .gpu)
    }

    func testDetectHonoursTheGuard() {
        _ = launch(pid: 1, os: ProcessInfo.processInfo.operatingSystemVersionString).begin()
        let profile = ComputeProfile.detect(neuralEngineGuard: NeuralEngineGuard(directory: directory))
        XCTAssertNotEqual(profile.hardware, .neuralEngine)
    }
}
