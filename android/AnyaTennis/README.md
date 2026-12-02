# Anya Tennis — native Android app

The Android sibling of [`ios/AnyaTennis`](../../ios/AnyaTennis/README.md): the same anya2
algorithm, ported file for file from Swift to Kotlin and checked against main's Python with
the same fixtures and tolerances. Published on Google Play as `com.build2launch.anyatennis`.

| Module | What | Status |
|---|---|---|
| **`:engine`** | anya2 stages 5–8 (tracks → end signals → detectors → reel), batch and live. Pure Kotlin, no Android. | **done: matches Python main exactly; live equals batch** |
| **`:perception`** | the pure half of Anya2Perception: decode, greyscale, letterbox, pose decode + NMS, the two passes, camera-track rules, perception log, live match analysis. Pure Kotlin. | **done: decode/grey/letterbox bit-exact with Python; live match = batch** |
| `:app` perception runtime | LiteRT `PoseRunner`, OpenCV 4.12 `OpenCvOps` | done |
| `:app` | Settings (court before/after, 4K/1080p) → record (court before: everything live; court after: near pass live) → Stop → (court after: tap the court on a recorded frame) → far pass + camera track for what is left (`CourtFinisher`) → reel, gallery/share/YouTube | built; emulator replay end to end |

## Settings

The gear on Home opens Settings (`SettingsScreen`), stored in `SharedPreferences("settings")` with the iOS key names (`AppSettings`):

| Key | Values | Default |
|---|---|---|
| `courtTiming` | `before` (tap the corners on the live preview; everything is analysed while recording) · `after` (tap them after Stop) | `before` |
| `resolution` | `uhd4k` (3840×2160, master 25 Mbps, ~15 GB/h) · `fhd1080` (1920×1080, master 10 Mbps, ~8 GB/h) | `uhd4k` |

- A match takes both when it is created and keeps them: its manifest's `sourceWidth/Height` say the size, and `liveCourt: true` says the court was tapped before recording. Resuming a paused match reopens the camera at its own size.
- A size the back camera can't record at 30 fps is disabled ("Not supported on this phone"). If the saved one isn't supported, new matches fall back to the other (`CaptureResolution.pick`).
- The far-band minimum is 8 analysis pixels (32 source px at 4K, 16 at 1080p), so both sizes accept the same courts.

## Court before recording (default)

Setup → **Calibrate** → Record. `CalibrateScreen` takes the four taps on the live preview (`PreviewMapping`); at Start recording `pipeline.grabNear()` gives the reference frame and `MatchController.create(corners, frame, …)` makes a `calibrated`, `liveCourt` match.

- **While recording:** the master, the 960×540 near proxy and the far-band proxy (`ProxyRecorder.BandRect`, native resolution, key frames shared with the near stream so segments cut together). `AnalysisScheduler` runs, per sample, `NearPass` → `perception.log`, then `FarPass` (on `anya.pose.far`) and `LiveMatchAnalysis.add` with the camera frame → `finish.log`, in the format `CourtFinisher` writes. The record screen shows the court outline and "near · far" player counts.
- **At Stop:** the scheduler drains any heat backlog, then `CourtFinisher` replays both logs (`DeferredLog`) and finds nothing left to decode, so the reel follows in seconds. A gap (a kill mid-recording) is filled from the master as in the after-Stop flow, so there is one finish path.
- If the court is re-tapped after Stop (the reference frame couldn't anchor the camera track), the match drops `liveCourt` and finishes as an after-Stop match.

## Court after Stop

As on iOS (see its README, "Court after Stop"), with `courtTiming = after` the four singles corners are tapped **after Stop**, on a frame of the recording: once the phone is up on a tripod or the fence its screen is out of reach.

- **While recording:** the master and a 960×540 near proxy. `AnalysisScheduler` runs the near pose pass live into `perception.log`. No far proxy is recorded, because the far band comes from the corners.
- **After Stop:**
  - The match waits for its court (`needsCourt`).
  - `CourtTapScreen` shows a near-proxy frame from the middle of the match, with a slider to pick another. That frame becomes the camera track's reference.
  - `CourtFinisher` then runs three threads that overlap:
    - `anya.master`: decodes the master and converts only the band's rows of each pose-sample frame, with the BT.601 table (`MasterBandReader`);
    - `anya.register`: registers camera samples with `SampleRegistrar`;
    - the caller: runs `FarPass` and `LiveMatchAnalysis.replay`, writing `finish.log`.
  - A kill resumes: `DeferredLog` merges the two logs. `deferredFarEqualsJoined` checks this on the corpus.
- Matches from older builds have their corners already, so they skip the taps.

## `:engine`

One Kotlin file per Swift file in `Packages/Anya2Engine/Sources/Anya2Engine` (`NearServe.kt` ↔
`NearServe.swift` ↔ `near_serve.py`, …). The constants keep their Python names in the same
`*Rules` objects. When you change a constant, change it in all three languages; the parity
tests will catch you if you don't. The walking classifier's trees are read from the iOS
package's `Resources/walking_model.json` through a Gradle resource dir, so there is one copy.

On top of the Swift README's list of "things that have to stay exactly as they are":
- **Swift's `max`/`min` are not Kotlin's.** Swift's `max(x, y)` is `y >= x ? y : x`, so a NaN `y`
  returns `x`; `maxOf` returns NaN. Use `smax`/`smin` (in `NumpyCompat.kt`) for any Double that
  might be NaN.
- **Transcendentals go through `StrictMath`**, not `Math`. Android may run per-device intrinsics,
  and the walking trees split on float32 features.
- **Sort comparators use `<` and `==`**, as Swift and Python tuples do, not `compareTo` (which
  orders -0.0 before 0.0 and NaN last).

### Checking it against Python

```bash
# 1. Export main's own stage outputs (needs the clips' cached pose passes; ANYA_DATA defaults to /Volumes/Anya/Data)
~/.pyenv/versions/anya-build/bin/python ios/AnyaTennis/tools/export_replay.py /tmp/anya2_replay

# 2. Compare (JDK 21: Android Studio's bundled JBR works)
cd android/AnyaTennis
ANYA2_REPLAY=/tmp/anya2_replay JAVA_HOME="/Applications/Android Studio.app/Contents/jbr/Contents/Home" ./gradlew :engine:test
```

`CorpusParityTest` and `LiveAnalysisTest` are ports of the Swift tests: homography (1e-12), tracks
bit for bit, walking and near_end (1e-6), the live score (1e-9), every detector's events, and
the reel's segments with their notes; then live under random chunking equal to batch, exactly.

**Results so far (2026-11-26):** four full GoPro matches from `~/AnyaGoPro/work`, staged as
`ANYA_DATA` folders (109k pose samples; 48 near serves, 165 far serves, 265 point ends, 145
reel segments), all pass. The 13 trusted corpus clips still need a run once `/Volumes/Anya` is
mounted.

## `:perception`

The model runtime and OpenCV plug in through two interfaces, `PoseRunner` (one per pass) and
`OpenCvOps`, so every decision tests on the JVM.

- **Decode is bit-exact with cv2.VideoCapture**, not approximate. `SwscaleBt601` reproduces
  swscale's table-driven yuv2rgb with the default BT.601 coefficients, for full and limited
  range. The iOS app uses vImage's BT.601 matrix, which is close but not exact.
- **Greyscale uses OpenCV 4.13's 15-bit weights** (3735, 19235, 9798), which is what camera.py
  runs in anya-build. The 14-bit weights the iOS port copied differ on about 0.1% of pixels.
- **The letterbox** is a port of the Swift fixed-point INTER_LINEAR, equal to Ultralytics'
  LetterBox at 640 (near) and 960 (far, upscaled).
- **`PerceptionLog`** writes the iOS byte format, so a log from either app replays on the other.

```bash
~/.pyenv/versions/anya-build/bin/python android/AnyaTennis/tools/make_perception_fixtures.py /tmp/pfx \
    near=WORK/x_proxy540.mp4 far=WORK/x_farband.mp4
ANYA2_PERCEPTION_FIXTURES=/tmp/pfx ANYA2_REPLAY=/tmp/anya2_replay ./gradlew :perception:test
```

`LiveMatchAnalysisTest` replays each match's pose samples through the camera queue. The
camera warps are Python's, with 10% failing at random. It checks that committed warps never
change and that `finish()` equals `runBatch` with the finished track.

## `:app` (the Android app)

Port of `ios/AnyaTennis/AnyaTennis`: `app/` (AppModel, MatchController, RecordingService), `capture/` (Camera2 4K30 or 1080p30 → one GL pipeline → HEVC master in a fragmented MP4, 960x540 near and native far-band H.264 proxies in 2 s segments), `analysis/` (AnalysisScheduler, LiteRT pose, OpenCV 4.12 through JNI in `src/main/cpp`), `output/` (passthrough reel, Gallery, hidden YouTube), `screens/` (Compose), `storage/`.

- The pose model `app/src/main/assets/pose.tflite` is git-ignored; make it with `ios/AnyaTennis/tools/export_pose_tflite.py`.
- Debug replay through the real recording path: copy a clip into the app's files (`adb shell run-as com.build2launch.anyatennis cp /data/local/tmp/x.mp4 files/x.mp4`), then `adb shell am start -n com.build2launch.anyatennis/.app.MainActivity --es replay /data/data/com.build2launch.anyatennis/files/x.mp4 --es corners x1,y1,...,x4,y4 --ef speed 0`. It follows the court-timing setting: `before` applies the corners to the file's first frame at create time (all analysed live) and logs the seconds from Stop to the reel; `after` taps them on the recorded frame nearest 10 s after Stop.
- Re-run Finish on a match (restores from its perception log, no pose; cuts the reel again): `adb shell am start -n com.build2launch.anyatennis/.app.MainActivity --es refinish <match id>`. Debug builds log each segment's stage times (`AnyaAnalysis`) and the reel segments and cut time (`AnyaMatch`).
- Timing: debuggable ART runs the Kotlin loops several times slower, so time on the `bench` build (release code, debug key, package `.bench`): `./gradlew :app:assembleBench`, install, `adb shell cmd package compile -m speed -f com.build2launch.anyatennis.bench`, then `adb shell am start-foreground-service -n com.build2launch.anyatennis.bench/com.build2launch.anyatennis.BenchService` and read `AnyaBench` in logcat. Pixel 9 Pro, 1080p match, run as a service behind another app: the two passes overlapped on the GPU take 69 ms per sample (14.4 samples/s; live needs 15), GPU-bound (the interpreters alone are 52 ms). Before the speed-ups it was 118 ms one after the other. XNNPACK on the CPU is 5-10x slower than the GPU and gains nothing from more threads, so a pass moved to the CPU only slows things down.
- The arm64 emulator on Apple silicon kills XNNPACK with SIGILL, so on the emulator pose runs on the plain CPU kernels (slow). Real phones use the GPU delegate, else XNNPACK.
- Reel cuts start on the key frame at or before each point (up to 1 s early): MediaMuxer has no edit lists.
- Release: `./gradlew :app:bundleRelease`, signed from `~/.anya/keystore.properties` (see PLAY_STORE.md).
