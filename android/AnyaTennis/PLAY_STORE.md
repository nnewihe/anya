# Anya Tennis on Google Play

The app is `com.build2launch.anyatennis`, published from the personal Play developer account smarttenniswithandy@gmail.com.
Nothing has been uploaded yet. This page is the plan and the text to paste; the iPhone equivalent is `ios/AnyaTennis/APP_STORE.md`.

Play rules below were checked on 2026-11-26. Sources are at the bottom; re-check the ones marked with a date before each step, because Google moves them every year.

## Building a release

Play requires new apps and updates to target **Android 16 (API 36)** since 31 August 2026 [1]. Set `targetSdk = 36` (and `compileSdk` at least 36) in `app/build.gradle.kts`. The next bump is usually announced for August each year.

1. Bump `versionCode` in `app/build.gradle.kts`. Every upload needs a higher `versionCode` than any build already uploaded to *any* track, including Internal testing; Play refuses a repeat. `versionName` (e.g. `0.1.0`) changes only for a new user-visible version, and should match the iOS marketing version.
2. Build the App Bundle, from `android/AnyaTennis`:

   ```bash
   ./gradlew :app:bundleRelease
   ```

   The signed bundle is `app/build/outputs/bundle/release/app-release.aab`. Play only accepts AABs for new apps, not APKs.
3. Upload it in Play Console → Test and release → the track → **Create new release**. Play checks the bundle in a few minutes; review for a closed or production track can take hours to a few days.

## Upload key and Play App Signing

Play App Signing is on (it is mandatory for AABs). Google holds the **app-signing key** that users' installs are signed with. We hold only the **upload key**, which proves an upload came from us; if it is lost, Google can reset it, so losing it is an inconvenience, not the end of the app.

Generate the upload key once, outside the repository. macOS has no Java on the PATH, so use Android Studio's `keytool`:

```bash
"/Applications/Android Studio.app/Contents/jbr/Contents/Home/bin/keytool" -genkeypair -v -keystore ~/anya-upload.jks -alias upload -keyalg RSA -keysize 2048 -validity 10000
```

Keep `anya-upload.jks` and its password in the password manager as well as on disk. Never commit it; `.gitignore` already excludes `*.jks`, `*.keystore` and `keystore.properties`.

Point the build at it with `~/.anya/keystore.properties`, outside every checkout, so the main repository and every worktree sign the same way:

```properties
storeFile=/Users/tennis/anya-upload.jks
storePassword=...
keyAlias=upload
keyPassword=...
```

`app/build.gradle.kts` reads that file (or an `android/AnyaTennis/keystore.properties`, gitignored, which overrides it) into the `upload` signing config. Without either file, release builds come out unsigned and debug builds are unaffected.

On the first upload Play asks how to handle signing: choose **Use Google-generated key**. Afterwards, Play Console → Test and release → App integrity → **App signing** shows the SHA-1 and SHA-256 of both keys. The YouTube step below needs both SHA-1s.

## Track plan for a new personal account

Personal accounts created after 13 November 2023 cannot go straight to production [2]. The order is:

1. **Internal testing** (up to 100 testers by email, no review, available in minutes). Use it to check the bundle installs and records on real phones. It does not count toward the requirement below.
2. **Closed testing.** Create a closed track, add testers by email list or Google Group, and publish a release (this one is reviewed). At least **12 testers must be opted in, continuously, for the 14 days** before you apply [2]. An open test does not count. Testers opt in from the web link Play gives you and then install from the Play Store; somebody who opts out and back in restarts their own 14 days, so recruit 15–20 to have margin. Ask them to actually record a match: Google looks at engagement, not just the opt-in count.
3. **Apply for production access** from the Dashboard once the 14 days are up. It is not automatic. Google asks three groups of questions [2], with free-text answers:
   - **About your closed test:** how you recruited testers, how easy it was, how engaged they were, and a summary of the feedback you got and how you collected it.
   - **About your app:** who it is for, what value it gives them, and how many installs you expect in the first year.
   - **Production readiness:** what you changed because of the test, and how you decided the app is ready.

   Google says it usually answers within 7 days. If refused, keep the closed test running, act on the reasons, and apply again.
4. **Production.** Start with a staged rollout (e.g. 20%) and widen it once Android vitals show no crash spike.

Keep a short log during the closed test (who tested, which phones, what broke, what you fixed). It is the raw material for the application.

**Closed test description for testers**

> Anya Tennis turns an Android phone on a tripod into a match recorder. Put the phone behind the baseline, tap the four corners of the singles court, and record. The app finds where every point starts and ends while you play and cuts a highlight reel of just the points as soon as you tap Stop. Everything runs on the phone: no account, no upload, no server.
>
> Please record a real match or practice set, ideally 15 minutes or more, from a tripod or fence mount behind the baseline. Check that the court screen accepts your four taps, that the "analysis N s behind" counter keeps moving, and that the reel after Stop has your points and not the gaps between them. In Settings (the gear on the first screen), also try "Mark the court: After recording" (you tap the corners on a frame of the recording after Stop) and "Recording quality: 1080p". Try locking the screen and taking a call mid-recording too. Send your phone model and anything that looked wrong to smarttenniswithandy@gmail.com.

## Store listing (Grow users → Store presence → Main store listing)

| Field | Text |
|---|---|
| App name (30) | Anya Tennis |
| Category | Sports (app, not game) |
| Tags | Sports, Video recording (pick the closest offered) |
| Contact email | smarttenniswithandy@gmail.com |
| Website | https://anyatennis.com |
| Privacy policy | https://nnewihe.github.io/anya/privacy.html#android |
| Price | Free, no in-app purchases, no ads (answer "No" to "Contains ads") |

**Short description (80)**

> Record from a tripod, tap the court once: a reel of every point after you stop.

(79 characters; the limit is 80.)

**Full description (4000)**

> Anya Tennis records your tennis match and cuts out everything that isn't tennis.
>
> Put your Android phone on a tripod behind the baseline, tap the four corners of the singles court, and press record. While you play, Anya watches both players, recognises serves at either end, and spots when each point is over. Tap Stop and your highlight reel is ready in moments: every point, in order, without the walking, towel breaks and ball-collecting in between.
>
> • Records in 4K or 1080p, with the full match kept alongside the reel
> • Finds point starts from serves at both ends of the court, and point ends from how the players move
> • Phone out of reach on the tripod? Choose to tap the court after the match instead, on a frame of the recording
> • Keeps recording with the screen off, and pauses safely if a call comes in
> • Save to your Gallery, share, or upload to your own YouTube channel
> • Private by design: no account, no server. Your video never leaves your phone unless you send it somewhere.
>
> Needs a phone whose rear camera records 4K or 1080p at 30 frames per second, and free storage to start a match: at least 10 GB at 4K (about 15 GB an hour), 5 GB at 1080p (about 8 GB an hour). A tripod or fence mount is strongly recommended.

Drop the YouTube clause from the bullet until the Android OAuth client below exists and the upload is switched on in the app.

### Graphics

Files are in `store/`, generated from the iOS app icon by `store/make_graphics.py` (rerun it if the icon changes).

| Asset | Requirement [3] | File |
|---|---|---|
| App icon | 512×512, 32-bit PNG with alpha, ≤1 MB; full-bleed square, Play applies the mask | `store/icon-512.png` |
| Feature graphic | 1024×500, JPEG or 24-bit PNG, no alpha; required | `store/feature-graphic-1024x500.png` |
| Phone screenshots | 2–8, JPEG or 24-bit PNG, each side 320–3840 px, long side ≤ 2× short side | not yet taken |

**Screenshots:**
- The app is landscape, so take landscape 1920×1080 (or the phone's native 16:9) screenshots of the court taps, Settings, recording with the status bar, Finish, and the reel. At least 4 at 1080 px or more on the short side makes the app eligible for Play's recommendations.
- Capture from a phone with `adb exec-out screencap -p > shot.png`, or from an emulator. Crop or scale anything taller than 2:1 (many phones are 20:9) to stay within the aspect limit.
- Tablet and Chromebook screenshots are optional; skip them unless the app is tested on tablets.

## App content (Policy → App content)

### Privacy policy

`https://nnewihe.github.io/anya/privacy.html#android`. The Android section describes the same behaviour as the iPhone one.

### Ads

No.

### App access

"All functionality is available without special access." Then add these instructions, adapted from the iOS review notes:

> Anya Tennis records a tennis match from a phone on a tripod and makes a highlight reel of the points. It needs a tennis court to show its main result. Without one, reviewers can still try the full flow:
> 1. Tap **New match** and allow the camera and microphone (and notifications, used for the recording notification).
> 2. Tap **Next: mark the court**, tap any four points on the camera picture as the "court corners", for example the corners of a table or a room, and tap **Start recording**.
> 3. Tap **Stop** after a minute, then **Stop and make the reel**. The app finishes the analysis, and if it finds no points it says so ("No points were found in this recording") and keeps the full recording, which can be saved to the Gallery.
>
> Settings (the gear on the first screen) can move the corner taps to after Stop, on a frame of the recording, and switch recording from 4K to 1080p.
>
> The app needs a rear camera that records 4K or 1080p at 30 fps, and free storage to start recording: at least 10 GB at 4K (a match is about 15 GB an hour) or 5 GB at 1080p (about 8 GB an hour).
>
> There is no account or login. The optional YouTube upload uses Google Sign-In only to authorize uploading to the user's own channel; it is not a way of logging in to the app. All analysis runs on the device, and the app has no server.

### Content rating (IARC questionnaire)

- Email: smarttenniswithandy@gmail.com. Category: **"All Other App Types"** (it is not a game, social app or reference app).
- Violence, fear, sexuality, language, controlled substances, crude humour, gambling: **No** to every question.
- **Does the app allow users to interact or exchange content?** No. The share sheet and YouTube upload hand a file to another app or service; users cannot see or contact each other inside Anya. (If a later version adds anything social, revisit this.)
- **Does the app share the user's current physical location with other users?** No.
- **Does the app allow users to purchase digital goods?** No.
- **Is it a web browser or search engine?** No.
- Expected result: Everyone / PEGI 3 / USK 0, matching the iOS 4+.

### Target audience and content

- Target age groups: **13–15, 16–17 and 18+**. Leave every under-13 band unticked: the privacy policy says Anya is not directed at children under 13, and ticking any of those bands brings in the Families policy.
- "Could your store listing unintentionally appeal to children?" No.

### Data safety

Google defines "collected" as data transmitted off the device by the app, and data processed only on the device need not be disclosed [4]. It also exempts data the user transfers themselves as part of a feature they deliberately use, where they expect it to go [4].

- **Does your app collect or share any of the required user data types?** **No.**
- That makes the rest of the form not apply, and the listing shows "No data collected" and "No data shared with third parties".
- Reasoning to keep on file, in case review asks:
  - Video and audio stay in the app's private storage. Pose and court analysis runs on the phone; nothing is sent to us, and the developer has no server.
  - Saving to the Gallery and the system share sheet happen only when the user taps them, and the user chooses the destination.
  - The YouTube upload is a user-initiated transfer: the user signs in with Google, picks the reel and its visibility, and the app sends it straight from the phone to the YouTube Data API. The developer receives nothing, not the video, not the token, not the account. The token is kept in the app's private storage on the phone.
  - No analytics, crash reporting or ads SDKs are in the build. Before each release, check `app/build.gradle.kts` dependencies still contain none (Firebase, Crashlytics, Play Services ads/measurement would each change this answer).
- **Data encrypted in transit / deletion request:** not asked once the first answer is No.

### Foreground service declaration

The app targets Android 14+, so each foreground service type it uses must be declared in App content [5]. One service, `RecordingService`, runs in two phases:

- **Recording:** `camera|microphone` (`FOREGROUND_SERVICE_CAMERA`, `FOREGROUND_SERVICE_MICROPHONE`). Recording continues with the screen off for the length of a match.
- **Finishing:** after Stop, `mediaProcessing` on Android 15+ (`FOREGROUND_SERVICE_MEDIA_PROCESSING`), `dataSync` on older versions (`FOREGROUND_SERVICE_DATA_SYNC`). It finishes analysing the recording and cuts the highlight reel, which can take minutes after a long match. Without it Android freezes the app as soon as the user switches away, and the reel never finishes (seen on a Pixel 9 Pro).

Declare all four types.

- Camera and Microphone use case: user-initiated recording of a video with sound that continues while the screen is off or the app is in the background.
- Media processing / Data sync use case: on-device processing of the user's own recording into a highlight video, started by the user tapping Stop, with an ongoing "Making the reel" notification. Nothing is uploaded.
- Description:

  > The user starts recording a tennis match from a phone on a tripod. Matches last an hour or more, so the recording runs as a foreground service with an ongoing "Recording" notification and continues when the screen turns off. When the user taps Stop (in the app or the notification), the camera and microphone are released and the same service switches to processing the recording on the phone into a highlight reel, with a "Making the reel" notification; it ends when the reel is saved. The camera and microphone are never used except while the user is setting up or recording.

- **Demo video** (required; an unlisted YouTube link): about 30 seconds showing the user tapping New match, tapping the four court corners on the camera picture, starting the recording, the ongoing notification appearing, the screen turning off and back on with recording still running, then tapping Stop, and the "Making the reel" notification until the reel is ready. Google rejects videos that do not show the user starting the capture [5].

### Other declarations

- **Government app / financial features / health:** No.
- **News app:** No.
- **Photo and video permissions:** the app only writes to the Gallery through `MediaStore` and declares no `READ_MEDIA_*` permission, so this declaration should not appear. If it does, a dependency added one.

## YouTube upload (later)

The upload stays hidden in the Android app until it has its own OAuth client:

1. In the Google Cloud project that holds the iOS client, go to APIs & Services → Credentials → **Create credentials → OAuth client ID → Android**.
2. Package name `com.build2launch.anyatennis`, and the **SHA-1 of the Play app-signing key** (from App integrity → App signing). Installs from Play are signed with that key.
3. Create a second Android client with the **SHA-1 of the upload key** (`keytool -list -v -keystore ~/keys/anya-upload.jks -alias anya-upload`), so locally built release builds can sign in too. Add a third with the debug keystore's SHA-1 if you test from Android Studio.
4. The consent screen and the `youtube.upload` scope are already set up for iOS and are shared. While the consent screen is in Testing mode only listed test users can sign in, so add the closed testers there or keep the feature hidden until verification.
5. Turn the upload on in the app, add YouTube back to the description bullet, and recheck the Data safety reasoning above (the answer stays No).

## Sources (checked 2026-11-26)

1. Target API level requirements for Google Play apps — https://developer.android.com/google/play/requirements/target-sdk and https://support.google.com/googleplay/android-developer/answer/11926878 (new apps and updates must target API 36 from 31 Aug 2026).
2. App testing requirements for new personal developer accounts — https://support.google.com/googleplay/android-developer/answer/14151465 (12 testers, 14 continuous days, production access questions).
3. Add preview assets to showcase your app — https://support.google.com/googleplay/android-developer/answer/9866151 (icon, feature graphic, screenshot specs).
4. Provide information for Google Play's Data safety section — https://support.google.com/googleplay/android-developer/answer/10787469 (definitions of collection, on-device processing, user-initiated transfers).
5. Understanding foreground service and full-screen intent requirements — https://support.google.com/googleplay/android-developer/answer/13392821 (declaration in App content, video requirements per type).
