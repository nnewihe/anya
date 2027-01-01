# Anya Tennis — native iOS app

Record a match with the phone on a tripod. Settings (the gear on Home) picks
when the four singles corners are tapped: **before recording** (the default),
on the live preview, so everything runs live and the reel is ready seconds
after Stop; or **after recording**, on a frame of the recording, with only the
near pose pass live and the rest of anya2 run over the whole match after the
taps. Settings also picks the recording resolution, 4K (default) or 1080p. The app
is pure Swift: Core ML for pose, AVFoundation for capture and cutting, and
OpenCV only for camera-bump registration.

| Milestone | What | Status |
|---|---|---|
| M0 | Spikes; Python changes on main (causal far band, …) | far-band comparison run (below); no PR to main yet |
| **M1** | **Batch engine: anya2 stages 5–8 in Swift** | **done: matches main exactly on all 13 corpus clips** |
| **M2** | **Live engine: about 7 s behind, finalised at Stop** | **done: identical to batch on all 13 clips, under random chunking** |
| **M3** | **Perception: letterbox, Core ML pose, camera track, far band** | **done: see "Perception"** |
| **M4** | **Capture: calibrate → record → stop, interruptions, recovery after a kill** | **built; simulator replay end to end; not yet run on a phone** |
| **M5** | **Live analysis while recording, and the reel** | **built; simulator replay end to end** |
| **M6** | **Match info, Photos, Share, YouTube** | **built; YouTube waits for the OAuth client** |
| **P1** | **Account and Premium: sign-in, StoreKit 2, the reel gate (`Account/`)** | **built; StoreKitTest + stub backend in the simulator; waits for GoogleService-Info.plist and the deployed functions (APP_STORE.md)** |

## Devices and compute

The app runs on **iOS 16 and later, from the iPhone X (A11) up**. The iPhone X's last iOS is 16, and it records 4K30 and encodes HEVC, so capture is the same on every phone. 1080p (Settings) is offered where the camera supports it; the far band is then half the pixels each way, and far-player accuracy at 1080p has not been scored on the corpus. The app uses `ObservableObject` rather than `@Observable`, because Observation needs iOS 17. The pose model is exported with `minimum_deployment_target=iOS16` (Core ML spec 7). It's the same weights as the earlier iOS 17 export, and its outputs were bit-identical on the CPU and the Neural Engine.

Pose runs wherever is fastest on the phone. `ComputeProfile` (in `Anya2Perception`) decides once per launch:

| Device | Detected by | Runs on | Planning hints |
|---|---|---|---|
| A12 and later on iOS 17+ | `MLModel.availableComputeDevices` lists the Neural Engine | Neural Engine (`.all`; Core ML spills unsupported ops to GPU/CPU) | 17.4+: `reshapeFrequency .infrequent` |
| A12 and later on iOS 16 | Metal GPU family `apple5` | Neural Engine (`.all`) | none on iOS 16 |
| iPhone X / 8 (A11) | not `apple5` | GPU (`.cpuAndGPU`): A11 has a Neural Engine, but Core ML can't use it | none on iOS 16 |
| Neural Engine crashed under this OS build | `NeuralEngineGuard` marker left by a dead launch | GPU (`.cpuAndGPU`) until the OS updates | as above |
| Simulator | | CPU | |

**Benchmark** (`anya2-bench`, M4 MacBook Pro on battery, macOS 15.6.1). The input is 240 samples from an app-recorded 4K match, with a 1152×320 far band. Each figure is the second of two runs and covers both passes: letterbox, pose, decode and NMS. Decoding the proxies adds 0.96 ms per sample on every configuration. Hint levels stand in for iOS versions on the same hardware.

| Runs on | Pose ms/sample (iOS 16 / 17.4 / 18 hints) | Analysis s per minute recorded | × real time |
|---|---|---|---|
| CPU | 20.96 / 21.09 / 21.83 | ≈ 20 | 3.0× |
| GPU | 12.16 / 11.71 / 11.82 | ≈ 11.5 | 5.2× |
| Neural Engine | 7.75 / 7.69 / 7.63 | ≈ 7.8 | 7.7× |
| `.all` (shipped on A12+) | 7.60 / 7.47 / 7.53 | ≈ 7.6 | 7.8× |

The chip decides speed. The OS hints don't change steady-state speed (under 2%, within noise).

The iOS 18 hint `specializationStrategy = .fastPrediction` made the Neural Engine's first load take 20.6 s, against 7.7 s without it. The far band's shape changes from match to match, so that cost could recur. It isn't used.

A phone is slower than the M4. On an A11's GPU, expect analysis to fall further behind the camera while recording. `AnalysisScheduler` already queues segments, so the only cost is a longer "Analysing the last of the recording…" wait after Stop.

Rerun the benchmark with `swift build -c release --product anya2-bench`, then `.build/release/anya2-bench MATCH_DIR PoseModel.mlpackage [SEGMENTS] [ROUNDS]`. MATCH_DIR is an app match folder with `manifest.json` and `proxies/`.

To time the options on a phone, Debug builds accept `-AnyaComputeUnits cpu|gpu|ane|all` as a launch argument. `anya2-perceive` takes the same words, or `auto`, as its 7th argument.

### Neural Engine crash on OS 27

**What happened.** On macOS 27.2.1 (M4), the first Neural Engine prediction of the pose model up to build 0.1.0 (2) killed the process. Core ML didn't throw an error: it was a SIGTRAP in libBNNS under `E5RT::Ops::BnnsCpuInferenceOperation::ExecuteSync`. It crashed on `.cpuAndNeuralEngine` and `.all`, at every input shape (640×384, 960×192/288/480), and with or without `reshapeFrequency .infrequent`. CPU and GPU ran fine.

**Cause: the image input's `scale`.** The export had `ct.ImageType(scale=1/255)`. `MLComputePlan` shows Core ML compiling that into two CPU ops, `mul` (×1/255) and `cast` to fp16. They run ahead of the 170 Neural Engine ops, and libBNNS traps executing that CPU segment. The pose network has nothing to do with it:

| Model (all fp16, ImageType input) | Neural Engine on macOS 27.2.1 |
|---|---|
| shipped pose model, spec 7 (iOS 16 target) | crash |
| same, re-exported for iOS 17 or iOS 18 | crash |
| one 3×3 conv, `scale=1/255` | crash |
| one 3×3 conv, no `scale` | runs |
| pose model, ×1/255 moved inside the network, no `scale` | runs |

**Fix.** `tools/export_pose_coreml.py` now multiplies by 1/255 as the network's first op, and the `ImageType` has no `scale`. The mul then runs on the Neural Engine after the input cast, so no CPU segment is left. The app's input doesn't change (BGRA 0..255). Same weights; checks on the re-export:

- fp32 gate against Ultralytics: IoU 1.000, conf 0.000, 0.55 px. Identical to before.
- fp16 with the Neural Engine allowed: 0.963 / 0.036 / 9.6 px. Identical to before.
- `PoseModelTests` gate: passes.
- `anya2-bench`: all 12 configurations run. Neural Engine is about 7 ms/sample, GPU about 14 ms (M4, macOS 27.2.1, 2 segments).
- Not done: the corpus wasn't re-scored against ground truth. Outputs differ from the old export by fp16 rounding only.
- The re-export used coremltools 9.0 with torch 2.11 (the pinned torch 2.7 env no longer exists).

**Safety net for faults we don't know about yet.** A SIGTRAP can't be caught at the first prediction, so `NeuralEngineGuard` works across launches:

1. Before each model instance's first Neural Engine prediction, it writes a marker file (OS build + pid) to Application Support/AnyaComputeGuard.
2. When the prediction returns or throws, it deletes the marker.
3. If a later launch finds a marker from another process under the same OS build, `ComputeProfile` picks the GPU.

The block is keyed by the OS build, so an OS update tries the Neural Engine again. The user sees one crash, not one per analysis. To see it work on a real crash:

```bash
anya2-bench --ane-guard MODEL.mlpackage
```

It makes the first `.all` prediction in a child process, then shows the profile the next launch would pick. With the pre-fix model on macOS 27.2.1 the child crashes (signal 5) and the profile falls back to the GPU. With the fixed model it keeps the Neural Engine. `NeuralEngineGuardTests` cover the marker logic.

**Which OS versions are affected.**

- macOS 27.2.1 (26B131): confirmed.
- iOS 27: **untested**. No iOS 27 device was available, and the simulator has no Neural Engine (the app runs pose on the CPU there). libBNNS and Core ML's E5 runtime are shared across Apple's OS family, so assume iOS 27 phones on A12+ would crash with the build 0.1.0 (2) model. That build is on TestFlight; the fix needs a new build.
- macOS 15.6.1: the same model ran on the Neural Engine (the benchmark above).
- iOS 16–18 / iPhones generally: not checked.

## The app (`AnyaTennis/`)

| Folder | What |
|---|---|
| `App/` | `AnyaTennisApp` (screens, app model), `MatchController` (one match from the first frame to the reel) |
| `Screens/` | Home (tagline, Start a match, My matches, gear), Settings (court before/after, 4K/1080p), Setup (aim the camera; court after), Calibrate (aim and tap the 4 corners on the live preview; court before), Record (live status), Paused, CourtTap (court after: tap the 4 singles corners on a recorded frame), Finish (progress, match info), match list, match detail; `Theme.swift` holds the colours, cards and buttons |
| `Capture/` | `CameraSession` (4K or 1080p at 30 fps, stabilisation off), `MasterRecorder` (fragmented HEVC .mov, 25 / 10 Mbps), `ProxyRecorder` (2 s near proxy segments at 15 Hz, plus far-band segments when the court is known), `FrameScaler`, `FileReplay` (Debug: a file instead of the camera) |
| `Analysis/` | `AnalysisScheduler` (live: segment → near pose → `perception.log`; court known: far proxy → far pose, near frame → camera registration → `finish.log`); `CourtFinisher` (whatever `finish.log` lacks: master → far band → far pose, camera track; then anya2) |
| `Storage/` | `MatchStore` (one folder per match), `MatchManifest`, `CalibrationFrame`, `RecordedFrames` (proxy frames to tap the court on) |
| `Output/` | `ReelExporter` (passthrough cut across parts), `PhotosSaver`, `YouTubeUploader` (resumable, background) |

How a match flows:
1. **Set up.** Aim the camera so the whole court is in the picture and tap Start recording. Nothing to tap on the court yet: once the phone is up on a tripod or the fence its screen is out of reach.
2. **Record.** The camera thread writes the master `.mov`, plus a 15 Hz 960×540 proxy cut into 2 s segments. As each segment lands, `AnalysisScheduler` runs the near pose pass on it (it needs no court) and appends to `perception.log`.
3. **Interruption** (a call, or leaving the app). The part is closed and the match is *paused*; Resume starts a new part on the same timeline.
4. **Kill.** On the next launch the master's last fragment gives the part's length and the match is paused. The near pass resumes after the last `perception.log` entry.
5. **Stop.** The match *needs its court*. The near backlog keeps draining.
6. **Tap the court.** On a frame from the middle of the match (a scrubber picks another), decoded from the near proxy exactly as analysis reads it. That frame is the camera track's reference; the far band (`FarBand`) comes from the corners.
7. **Finish.** `CourtFinisher` runs everything that needs the court over the whole match and `ReelExporter` cuts the reel by passthrough. A kill here resumes from `finish.log` (see "Court after Stop").

**Court before recording** (Settings, the default). Step 1 is `CalibrateView`: the four corners are tapped on the live preview, and the preview frame at Start (scaled to 960×540) becomes the camera track's reference; `MatchController.create` rejects a frame registration can't anchor before anything is recorded. The manifest gets `liveCourt = true`, `ProxyRecorder` also writes `proxies/far-NNNNN.mp4` (the band's even-aligned crop, native resolution), and `AnalysisScheduler` runs the far pass and camera registration per sample and writes `finish.log` exactly as `CourtFinisher` would (near empty, far people, warp). Stop skips step 6; in step 7 `CourtFinisher` replays both logs and has nothing left to decode, so only stages 5–8 and the cut remain. If the live far work stops (a far segment lost, an unreadable segment), `finish.log` ends there and `CourtFinisher` does the rest from the master. Re-tapping the court after Stop (an unusable frame) drops `liveCourt` and redoes it all from the master.

A match from builds 1–2 (corners tapped before recording, no `liveCourt`) still finishes: it has its court, so Stop goes straight to step 7, which ignores the far people its log already holds.

Build: `xcodegen` (spec in `project.yml`; the generated project is checked in), and `tools/build_opencv.sh` once (OpenCV is not checked in).

To replay a corpus clip in the simulator through the real recording path:
```bash
xcrun simctl launch --console-pty booted com.build2launch.anyatennis \
  -AnyaReplay /path/snippet.mp4 -AnyaCorners "82,384,877,378,579,250,419,245"
```

The replay follows Settings (`-courtTiming before|after` overrides it for one launch). Before: the corners are applied to the file's frame at 10 s before recording starts, and the log reports how long finishing took after Stop. After: the replay records the file, stops, then taps the court with those corners on the recorded frame nearest 10 s, as a user would after Stop.

## Court after Stop

With Settings on *after recording*, the court is tapped after Stop, so the far pass, the camera track and stages 5–8 can't run while recording. `CourtFinisher` runs them afterwards, per pose sample:

| Thread | Work | Hardware |
|---|---|---|
| 1 | Decode the 4K master (every frame: HEVC is long-GOP), crop the far band out of each pose-sample frame in YUV, convert with BT.601 | video decoder |
| 2 | Register each camera-sample frame of the near proxy against the tapped frame (`SampleRegistrar`, the same rules as `LiveCameraTrack`) | CPU (OpenCV) |
| caller | Near people from `perception.log`, the far pass (`FarPass`), the warp → `LiveMatchAnalysis.replay` → `finish.log` | Neural Engine / GPU |

**Timing** (`anya2-bench deferred`, M4 MacBook Pro, macOS 27.2.1, GPU, 85 s app-recorded 4K match, 1152×320 band), per pose sample:

| Step | ms |
|---|---|
| Decode the master + crop + BT.601 | 7.1 (283 fps) |
| Far pass | 6.5 |
| Registration (every 3rd sample, amortised) | 5.6 (16.8 per camera sample) |
| Near pass (live, for comparison) | 5.8 |

In sequence that's about 17 s per minute recorded; with the three threads overlapping, about 7 ms per sample, roughly 6–7 minutes per hour of match on the M4. A phone is slower; measure on one with `anya2-bench deferred MATCH_DIR PoseModel.mlpackage` before promising a number.

**Neural Engine on macOS 27.2.1.** The timings above are GPU because the pose model up to build 0.1.0 (3) crashed on the Neural Engine there. See "Neural Engine crash on OS 27" for the cause and the fix, which ships in build 0.1.0 (4).

**Resuming.** `finish.log` has the same format as `perception.log`: each entry carries the far people and the warp, with near empty. `DeferredLog.readEach` merges the two logs by source frame, so after a kill the analysis is rebuilt in seconds and the loop carries on. `testDeferredFarEqualsJoined` checks that this, under random chunking and a torn write, equals the joined run (corpus needed: `ANYA2_REPLAY`).

**iOS background limit.** The finisher keeps the screen awake and asks for background time, but iOS suspends the app soon after it leaves the foreground. It then carries on when the app is opened again; Finish resumes it after a kill.

YouTube needs one manual step. Create an iOS OAuth client for `com.build2launch.anyatennis` in Google Cloud. Put its client ID in `project.yml` as `GIDClientID`, and add its reversed ID as a URL scheme. Until then the button is hidden.

## Perception

| Piece | Checked against | Result |
|---|---|---|
| `UltralyticsLetterbox` | `cv2.resize(INTER_LINEAR)` + Ultralytics padding, 30 real frames | bit-exact (fixed-point weights, NEON vertical pass) |
| `PoseModel` decode + NMS, **fp32** | Ultralytics predict, same frames | same people; IoU 1.000, conf 0.0000, keypoints 0.55 px |
| `PoseModel`, **fp16** (shipped) | same | CPU: IoU 0.988, conf 0.016, 2.7 px; judged on the corpus instead |
| `CameraRegistration` | `camera.py` self-test scenes | jostles undone to < 0.3 px |
| `LiveCameraTrack` | `camera.py` run fresh on Data/78's frames | 0.000 px. Main's cached track is one random FLANN-LSH draw, 3–6 px from any re-run |
| live camera bookkeeping | batch fill + smooth | identical under random failures |

**Against ground truth** (`tools/score_swift_perception.py --bt601`, the shipped configuration: fp16, Neural Engine allowed, BT.601 decode), 12 corpus clips (58 not run):

| | Near serves | Far serves (dets) | Point ends (dets) | Whole points |
|---|---|---|---|---|
| Python (main) | 58/63 | 83/91 (110) | 90/154 (178) | 116/154 |
| Swift | 57/63 | 83/91 (113) | 88/154 (176) | 113/154 |

For scale: just re-running Python's own pose on Data/21 moves its point-end recall from 10/12 to 7/12.

**BT.601, not the file's tag.** AVFoundation decodes BT.709-tagged video with 709; perceive.py reads through ffmpeg/OpenCV, which use BT.601, and the detectors were tuned on those colours. With the tagged matrix, point-end recall on Data/21 was 7/12; with BT.601 it is 9/12 (Python 10/12).

**Far band while recording.** The app sizes the far crop from the calibration frame alone (main uses the whole match's camera track). Over 13 clips: whole points 140 vs main's 137, far-serve recall 104 vs 100, point-end recall 113 vs 116 -- neutral within re-run noise.

**One model instance per pass.** Core ML re-plans whenever an instance's input shape changes. Alternating 640×384 and 960×H on one instance cost 60 ms per sample on the Neural Engine; with two instances it's 6.6 ms (M-series Mac).

**Why ±1 grey matters.** With a floating-point bilinear resize, far confidences moved by up to 0.02 and a far keypoint by 9.7 px, because the far player is small and borderline.

## Anya2Engine (`Packages/Anya2Engine`)

The anya2 pipeline from `pipeline/anya2` on main, one Swift file per Python
module. It's a SwiftPM package, so it builds and tests on macOS as well as iOS.

| If you want to change… | Swift | Python twin |
|---|---|---|
| near serves | `NearServe.swift` | `near_serve.py` |
| far serves | `FarServe.swift` | `far_serve.py` |
| the shared serve skeleton | `ServeCommon.swift` | `serve_common.py` |
| point ends, the live score | `PointEnd.swift` | `point_end.py` |
| the four "between points" pose signals | `NearEnd.swift` | `pipeline/near_end.py` |
| the walking classifier | `Walking.swift` (+ `Resources/walking_model.json`) | `walking/features.py`, `walking/predict.py` |
| reel shape and rules | `Orchestrator.swift` (`ReelConfig`) | `orchestrator.py` |
| player slots | `Tracks.swift` | `tracks.py` |
| court geometry, the two gates | `Court.swift` | `court.py`, `walking/court.py` |
| ramps, running max, gap filling | `Signals.swift` (read the "two families" note) | `signals.py` |
| numpy behaviours we depend on | `NumpyCompat.swift` | — |
| stages 5–8 end to end | `BatchRun.swift` | `run.py` |

Constants keep their Python names (`TROPHY_MIN`, `W_HOME`, …), grouped per
module (`NearServeRules`, `TrackRules`, …). Search
[docs/anya2/NOTES.md](../../docs/anya2/NOTES.md) for a name to find why it has
its value. When you change a constant, change it in both languages, or the
parity tests will tell you.

### Things that have to stay exactly as they are

- **Python's `round` is half-to-even.** Window sizes like `0.7 s × 15 Hz = 10.5`
  round to 10, so use `pythonRound`, never `.rounded()`.
- **The homography is OpenCV's recipe, not just any solve.** The 8×8 system is
  ill-conditioned, and Python maps onto a float32 court (8.22999954 m). Any
  other correct solver differs in the 7th digit, which was enough to flip a few
  walking-classifier splits. See `Homography.init(from:to:)`.
- **Tracks and near_end values are stored as float32**, as Python stores them.
- **`Data.withUnsafeBytes` needs an explicit `UnsafeRawBufferPointer` type.**
  Otherwise a byte read can bind to the deprecated typed overload and silently
  read the wrong bytes.

## Checking it against Python

```bash
# 1. Export main's own stage outputs for the corpus (needs /Volumes/Anya/Data)
~/.pyenv/versions/anya-build/bin/python ios/AnyaTennis/tools/export_replay.py /tmp/anya2_replay

# 2. Compare (release build; ANYA2_CLIPS="22 25" limits the clips)
cd ios/AnyaTennis/Packages/Anya2Engine
ANYA2_REPLAY=/tmp/anya2_replay swift test -c release -Xswiftc -enable-testing
swift run -c release anya2-replay /tmp/anya2_replay
```

`CorpusParityTests` checks, on every clip:
- the homography
- tracks, bit for bit
- walking probability and near_end signals
- the live score
- every detector's events, and the reel's segments, notes included

If you change the walking model, re-export it with `tools/export_walking_model.py`.
