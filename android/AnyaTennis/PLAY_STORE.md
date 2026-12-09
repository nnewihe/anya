# Anya Tennis on Google Play

The app is `com.build2launch.anyatennis`, published from the personal Play developer account smarttenniswithandy@gmail.com.
Nothing has been uploaded yet. This page is the plan and the text to paste; the iPhone equivalent is `ios/AnyaTennis/APP_STORE.md`.

> **Critical path: the closed test.** A personal account needs **12+ testers opted in for 14 continuous days** before it can even apply for production (see [Track plan](#track-plan-for-a-new-personal-account)). The clock runs on tester opt-in, not on a particular build, so upload whatever build exists to Closed testing **now**, before Premium is finished, and recruit 15–20 testers. Until production, testers get Premium through comp grants or gift codes.

From 0.2.0 (versionCode 6) the app has **accounts and Anya Premium** (Google Play subscription, server-verified). The sections marked *Premium* below changed for it; see [Premium setup](#premium-setup-firebase-and-play-console) for the one-time console work.

Play rules below were checked on 2026-11-26. Sources are at the bottom; re-check the ones marked with a date before each step, because Google moves them every year.

## Building a release

Play requires new apps and updates to target **Android 16 (API 36)** since 31 August 2026 [1]. Set `targetSdk = 36` (and `compileSdk` at least 36) in `app/build.gradle.kts`. The next bump is usually announced for August each year.

1. Bump `versionCode` in `app/build.gradle.kts`. Every upload needs a higher `versionCode` than any build already uploaded to *any* track, including Internal testing; Play refuses a repeat. `versionName` (e.g. `0.1.0`) changes only for a new user-visible version, and should match the iOS marketing version.
2. Build the App Bundle, from `android/AnyaTennis`:

   ```bash
   ./gradlew :app:bundleRelease
   ```

   The signed bundle is `app/build/outputs/bundle/release/app-release.aab`. A release build refuses to start without `app/google-services.json` (below), because it would ship with sign-in and Premium switched off. Play only accepts AABs for new apps, not APKs.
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

## Premium setup (Firebase and Play Console)

How it fits together: the app signs in with Firebase Auth (project `anya-tennis-61658`, the same accounts as desktop and iOS), calls the Cloud Functions in `functions/src/` (`getEntitlement`, `claimMatch`, `verifyPlayPurchase`, `deleteAccount`, region `us-central1`), and buys the `premium` subscription with Play Billing. **The app never acknowledges a purchase.** It sends the purchase token to `verifyPlayPurchase`, which checks it with the Play Developer API, links it to the account, grants Premium and acknowledges it. Play refunds a purchase that is not acknowledged within 3 days, so if the server side is broken, purchases refund themselves. The purchase carries `obfuscatedAccountId` = lowercase hex SHA-256 of the Firebase uid.

### 1. Firebase config (`google-services.json`)

1. Firebase console → project **anya-tennis-61658** → Project settings → Your apps → **Add app → Android**, package `com.build2launch.anyatennis`.
2. Add the SHA-1 **and** SHA-256 of: the Play app-signing key (App integrity → App signing), the upload key, and the debug keystore (`keytool -list -v -keystore ~/.android/debug.keystore -alias androiddebugkey -storepass android`). Google sign-in fails with error 10 ("developer error") for any key that is missing.
3. Download `google-services.json` and drop it at **`android/AnyaTennis/app/google-services.json`**. It is gitignored. Download it again after adding fingerprints, because it carries the OAuth clients.
4. Without the file, debug builds still compile and run with `FIREBASE_CONFIGURED = false`: no account icon on home, no sign-in, and the reel gate lets every match through. Release builds refuse to build.
5. Authentication → Sign-in method: **Google** (already on for desktop), **Email/Password** (already on), and **Apple**. Apple on Android uses Firebase's web flow: in the Apple provider set the Services ID, Apple Team ID, key ID and private key (the same ones as for iOS and web), and register `https://anya-tennis-61658.firebaseapp.com/__/auth/handler` as a Return URL on the Services ID in the Apple Developer portal.

### 2. Play Console: payments and the subscription

1. Setup → **Payments profile**: link or create it (needed before any paid product). Fill in tax and banking details.
2. Monetize with Play → Products → **Subscriptions → Create subscription**: product ID **`premium`**, name "Anya Premium". Product IDs can never be reused, so type it exactly.
3. Base plans (both **auto-renewing**, available in all countries you list the app in):
   - **`monthly`**: billing period 1 month, **$4.99**.
   - **`annual`**: billing period 1 year, **$39.99**.
   - Grace period 7 days or more, account hold on (both are defaults). Resubscribe: allow.
4. On each base plan, **Add offer**: offer ID **`trial-14d`**, eligibility **"New customer acquisition → Never had this subscription"**, one phase **Free trial, 14 days**. The app shows the trial only when Play returns this offer for the user, so Play enforces "once per Google account"; the server enforces once per Anya account.
5. Activate the base plans and offers.

### 3. Real-time developer notifications (RTDN)

1. In Google Cloud (the project linked to the Play Console, normally the Firebase project): Pub/Sub → **Create topic** `play-billing`.
2. On the topic, Permissions → Add principal **`google-play-developer-notifications@system.gserviceaccount.com`** with role **Pub/Sub Publisher**.
3. Play Console → Monetize with Play → **Monetization setup → Real-time developer notifications**: topic `projects/anya-tennis-61658/topics/play-billing`, notification content **Subscriptions, voided purchases, and all one-time products**. Save, then **Send test notification** and check `playNotifications` logged it (`firebase functions:log --only playNotifications`).

### 4. Service account for the server

1. Google Cloud → IAM → Service accounts → **Create** `play-billing@anya-tennis-61658.iam.gserviceaccount.com`, no project roles. Create a JSON key.
2. Enable the **Google Play Android Developer API** in that Cloud project.
3. Play Console → **Users and permissions → Invite new user** → the service account's email → App permissions for Anya Tennis: **View financial data, orders and cancellation survey responses** and **Manage orders and subscriptions**.
4. Store the key as the function secret: `firebase functions:secrets:set PLAY_SA_KEY < key.json`, then delete the local file. Permissions can take up to 24 hours to reach the API (until then, `verifyPlayPurchase` gets 401s).

### 5. Testing purchases

- Setup → **License testing**: add the testers' Google accounts, with response "RESPOND_NORMALLY". License testers buy with test cards, renewals run fast (a month renews every 5 minutes, a 14-day trial lasts 3 minutes), and nothing is charged.
- Purchases only work from a build installed **from Play** (internal or closed track), with the same `versionCode` or lower than the one on the track.
- Check, per the plan: a purchase becomes Premium in the app; Order management shows it **acknowledged** (no auto-refund after 3 days); the RTDN for it arrives; cancelling in Play ends Premium at the period end; a refund in Order management revokes it.

### 6. Demo account for review

Create a password account (e.g. `review.android@…`) in Firebase Authentication and give it a comp grant (Premium) with the server's comp tool. Put the email and password in **App access** below, and keep them in the password manager. Do not let it lapse while a review might be running.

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

> Anya Tennis turns an Android phone on a tripod into a match recorder. Put the phone behind the baseline, tap the four corners of the singles court, and record. The app finds where every point starts and ends while you play and cuts a highlight reel of just the points as soon as you tap Stop. The analysis runs on the phone: your video is never uploaded. Sign in (Google, Apple or email) to make a reel; your first match is free, and testers get Premium for the test.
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
| Price | **Free with in-app purchases** (Anya Premium subscription); no ads (answer "No" to "Contains ads"). Play shows "In-app purchases" automatically once the subscription is active. |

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
> • Private by design: all the analysis runs on your phone. Your video never leaves it unless you send it somewhere.
>
> Free: sign in and make a reel of 1 match every 60 days. Anya Premium: a reel of every match, on Android, iPhone and your computer, $4.99 a month or $39.99 a year, with a 14-day free trial for new subscribers. Cancel any time in Google Play.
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

*Premium:* choose **"All or some functionality is restricted"**, and add the demo account (Premium, so the reviewer never hits the paywall unless they sign out):

| Field | Value |
|---|---|
| Username | `REVIEW_ACCOUNT_EMAIL` (placeholder: fill in from the password manager; see Premium setup step 6) |
| Password | `REVIEW_ACCOUNT_PASSWORD` |
| Any other information | Sign in with "Email" on the Sign in screen (account icon on the home screen → Sign in, or it opens by itself after the first Stop). The account has Premium, so every match makes a reel. To see the paywall, create a new account with any email: its first match is free, and the second opens the paywall. |

Then add these instructions, adapted from the iOS review notes:

> Anya Tennis records a tennis match from a phone on a tripod and makes a highlight reel of the points. It needs a tennis court to show its main result. Without one, reviewers can still try the full flow:
> 1. Tap **New match** and allow the camera and microphone (and notifications, used for the recording notification).
> 2. Tap **Next: mark the court**, tap any four points on the camera picture as the "court corners", for example the corners of a table or a room, and tap **Start recording**.
> 3. Tap **Stop** after a minute, then **Stop and make the reel**. The app finishes the analysis, and if it finds no points it says so ("No points were found in this recording") and keeps the full recording, which can be saved to the Gallery.
>
> Settings (the gear on the first screen) can move the corner taps to after Stop, on a frame of the recording, and switch recording from 4K to 1080p.
>
> The app needs a rear camera that records 4K or 1080p at 30 fps, and free storage to start recording: at least 10 GB at 4K (a match is about 15 GB an hour) or 5 GB at 1080p (about 8 GB an hour).
>
> Making a reel needs an Anya account (Google, Apple or email). Free accounts get one reel every 60 days; Anya Premium (a Google Play subscription) removes the limit. Recording never needs an account. The match count and the subscription are checked with our server, which receives only the account, a random match id and the purchase token; the video and analysis stay on the device. Accounts can be deleted in the app (account icon → Delete account) or at https://nnewihe.github.io/anya/delete-account.html.

### Content rating (IARC questionnaire)

- Email: smarttenniswithandy@gmail.com. Category: **"All Other App Types"** (it is not a game, social app or reference app).
- Violence, fear, sexuality, language, controlled substances, crude humour, gambling: **No** to every question.
- **Does the app allow users to interact or exchange content?** No. The share sheet and YouTube upload hand a file to another app or service; users cannot see or contact each other inside Anya. (If a later version adds anything social, revisit this.)
- **Does the app share the user's current physical location with other users?** No.
- **Does the app allow users to purchase digital goods?** **Yes** (*Premium*: the Anya Premium subscription, through Google Play billing).
- **Is it a web browser or search engine?** No.
- Expected result: Everyone / PEGI 3 / USK 0, matching the iOS 4+.

### Target audience and content

- Target age groups: **13–15, 16–17 and 18+**. Leave every under-13 band unticked: the privacy policy says Anya is not directed at children under 13, and ticking any of those bands brings in the Families policy.
- "Could your store listing unintentionally appeal to children?" No.

### Data safety

Google defines "collected" as data transmitted off the device by the app, and data processed only on the device need not be disclosed [4]. It also exempts data the user transfers themselves as part of a feature they deliberately use, where they expect it to go [4].

*Premium* changed this from "No data collected". The answers:

- **Does your app collect or share any of the required user data types?** **Yes.**
- **Is all of the user data collected by your app encrypted in transit?** **Yes** (Firebase and Play over TLS).
- **Do you provide a way for users to request that their data is deleted?** **Yes**: in the app (account icon → Delete account) and on the web at **https://nnewihe.github.io/anya/delete-account.html** (Play requires the web URL too, under "Delete account URL").
- Data types, each **Collected: yes, Shared: no, Processed ephemerally: no, Required** (an account is needed to make a reel):

  | Category → type | Purpose | Why |
  |---|---|---|
  | Personal info → **Email address** | Account management | The Firebase account (Google, Apple or email sign-in). |
  | Personal info → **User IDs** | Account management, App functionality | The Firebase uid; its hash goes to Google Play as the purchase's account id. |
  | Financial info → **Purchase history** | App functionality, Account management | The Play subscription (purchase token, plan, renewal state) linked to the account, and the free-match ledger (date and a random match id). |

  Not collected: name (Apple and Google may pass one to Firebase Auth; the app does not read or store it beyond what Firebase keeps for the account, and it is not used), payment info (Google Play handles the card; we never see it), photos and videos, audio, location, app activity, device IDs, diagnostics.
- "Shared" stays **No**: Firebase/Google Cloud and Google Play act as our service providers, which Play does not count as sharing [4].
- Reasoning to keep on file, in case review asks:
  - Video and audio stay in the app's private storage. Pose and court analysis runs on the phone; no video, audio or analysis result is sent to us. `claimMatch` sends only a random match id and the platform.
  - Saving to the Gallery and the system share sheet happen only when the user taps them, and the user chooses the destination.
  - The YouTube upload is a user-initiated transfer: the user signs in with Google, picks the reel and its visibility, and the app sends it straight from the phone to the YouTube Data API. The developer receives nothing, not the video, not the token, not the account. The token is kept in the app's private storage on the phone.
  - No analytics, crash reporting or ads SDKs are in the build: Firebase is **Auth and Functions only**. Before each release, check `app/build.gradle.kts` still has no Analytics, Crashlytics or Play Services ads/measurement (each would add to these answers).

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

- **Government app / financial features / health:** No. (A subscription sold through Play billing is not a "financial feature".)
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
