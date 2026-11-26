# Anya Tennis — native Android app

The Android sibling of [`ios/AnyaTennis`](../../ios/AnyaTennis/README.md): the same anya2
algorithm, ported file for file from Swift to Kotlin and checked against main's Python with
the same fixtures and tolerances. Published on Google Play as `com.build2launch.anyatennis`.

| Module | What | Status |
|---|---|---|
| **`:engine`** | anya2 stages 5–8 (tracks → end signals → detectors → reel), batch and live. Pure Kotlin, no Android. | **done: matches Python main exactly; live equals batch** |
| `:perception` | letterbox, BT.601 decode, LiteRT pose, OpenCV camera track, far band, perception log | next (waits on the TFLite pose export) |
| `:app` | calibrate → record → live analysis → reel, gallery/share/YouTube | not started |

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
