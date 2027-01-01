# Anya Tennis on TestFlight and the App Store

The app record is `com.build2launch.anyatennis`, team `696S9GCN96` (set in `project.yml`).
Build 0.1.0 (1) was uploaded on 2026-11-26, 0.1.0 (2), the UI refresh, on 2026-11-27, 0.1.0 (3), the court tapped after Stop, on 2026-12-01, 0.1.0 (4), the Neural Engine crash fix, on 2026-12-01, 0.1.0 (5), centred home and lower court panel, on 2026-12-01, and 0.1.0 (6), Settings (court before or after recording, 4K or 1080p), on 2026-12-02, all with Xcode 27.2 / the iOS 27.2 SDK, minimum iOS 16.0.
0.2.0 (7) adds the Anya account and Premium (not uploaded yet; see "Premium" below).

## Before building 0.2.0: GoogleService-Info.plist

The Firebase client config is **not in the repo** (gitignored). Download it from the Firebase console → project `anya-tennis-61658` → Project settings → Your apps → the iOS app `com.build2launch.anyatennis` (add one if it isn't there), and save it as `AnyaTennis/Resources/GoogleService-Info.plist`. The "Firebase config" build phase (`tools/firebase_config.sh`) copies it into the app and registers its `REVERSED_CLIENT_ID` as the URL scheme Google sign-in returns through. In the Firebase console, enable the Apple, Google and Email/Password providers under Authentication → Sign-in method; Apple needs the Services ID, team and key that the web sign-in uses.

- Without the file, **Debug** builds run the account features against a local stub (`Account/StubBackend.swift`): sign-in, the free match, the paywall and a StoreKit purchase all work in the simulator. Launch with `-AnyaStubAccount YES` to use the stub even with the file present.
- Without the file, **Release** builds (and so archives) fail on purpose.
- Local purchases: the scheme's Run action uses `AnyaTennis/Account/Products.storekit` (Xcode → Product → Run; Debug → StoreKit → Manage Transactions to refund or expire). `AnyaTennisTests/PurchaseFlowTests` runs the same flow headless:

  ```bash
  xcodebuild -project AnyaTennis.xcodeproj -scheme AnyaTennis -destination 'platform=iOS Simulator,name=iPhone 16 Pro' ARCHS=arm64 test
  ```

  (`ARCHS=arm64` because the vendored OpenCV has no x86_64 simulator slice.)

## Uploading a build

Apple requires the current SDK. Uploads from Xcode 16 / iOS 18.5 were refused; the iOS 27 SDK is required from April 2027.

1. Bump `CFBundleVersion` in `project.yml`. Every upload needs a higher build number than the last; `CFBundleShortVersionString` changes only for a new store version. Then run `xcodegen`.
2. Archive, from `ios/AnyaTennis`:

   ```bash
   xcodebuild -project AnyaTennis.xcodeproj -scheme AnyaTennis -configuration Release -destination 'generic/platform=iOS' -archivePath build/AnyaTennis.xcarchive -allowProvisioningUpdates archive
   ```

3. Upload:

   ```bash
   xcodebuild -exportArchive -archivePath build/AnyaTennis.xcarchive -exportOptionsPlist tools/ExportOptions.plist -exportPath build/export -allowProvisioningUpdates
   ```

App Store Connect processes a build for 10–30 minutes, then it appears under TestFlight. Export compliance is already answered: `ITSAppUsesNonExemptEncryption = false`.

## TestFlight

**Internal testers** (users on the App Store Connect team, up to 100):
- Go to TestFlight → Internal Testing → **+**, and add the testers.
- Builds reach them with no review.
- Testers install the TestFlight app and accept the email invite.

**External testers** (any email, or a public link, up to 10,000):
- Create a group under External Testing and add the build.
- Fill in **Test Information** with the text below.
- The first build of each version goes through Beta App Review, usually about a day.

**Beta App Description**

> Anya Tennis turns a phone on a tripod into a match recorder. Put the phone behind the baseline and record. When you tap Stop, tap the four corners of the singles court on a frame of the recording, and the app finds where every point starts and ends and cuts a highlight reel of just the points, with the walking around and ball-collecting removed. The analysis runs on the phone and the video is never uploaded. Making a reel needs a free Anya account: one match every 60 days is free, and Anya Premium (14 days free, then a monthly or yearly subscription) makes a reel of every match.

**What to Test**

> Record a real match or practice set, ideally 15 minutes or more. Use a tripod or fence mount behind the baseline, high enough to see the whole court. Check that:
> - after Stop, the court screen accepts your four taps on a frame of the recording
> - the "analysis N s behind" counter keeps moving while you record
> - the reel after Stop contains your points and not the gaps between them
>
> Also try taking a call or leaving the app mid-recording, then resuming. Sign in with Apple, Google or email; your first match is free, and TestFlight purchases of Premium are never charged. Tell us your phone model and anything that looked wrong, especially points that were missed or cut short.

**Feedback email:** smarttenniswithandy@gmail.com

## Review notes

Use these for both Beta App Review and App Review. Fill in the demo account first: create it with email and password in the app (or the Firebase console), then give it a complimentary Premium grant (`grants.comp`) so the reviewer is not stopped by the free-match limit. Keep a second, **free** account ready in case review asks to see the paywall from a refused match.

> Anya Tennis records a tennis match from a phone on a tripod and makes a highlight reel of the points. It needs a tennis court to show its main result. Without one, reviewers can still try the full flow:
> 1. Tap **Start a match** and allow the camera.
> 2. Tap **Start recording**.
> 3. Tap **Stop** after a minute, then tap any four points on the frame shown as the "court corners", for example the corners of a table or a room, and tap **Make the reel**.
> 4. Making the reel needs an Anya account. Sign in with the demo account below (or with Sign in with Apple). The app analyses the recording, and if it finds no points it says so ("No points were found in this recording") and keeps the full recording, which can be saved to Photos.
>
> **Demo account (Premium):** email `DEMO_EMAIL_HERE`, password `DEMO_PASSWORD_HERE`.
>
> **Premium and the paywall.** Free accounts get one reel every 60 days; Anya Premium (auto-renewing, `anya.premium.monthly` and `anya.premium.annual`, each with a 2-week free trial) makes a reel of every match. To see the paywall: log out (gear at the top right → Log out), sign in with Apple or a new email account, record and make a reel (the free one), then record a second match: its reel opens the paywall and the match waits in My matches as "Waiting for Premium". The paywall is also reachable from the line under the home screen's buttons. It has Restore Purchases and links to the Terms of Use and Privacy Policy.
>
> **Accounts.** Sign in with Apple, Google or email and password. Account deletion: gear → Delete account, then type DELETE. Premium bought on our website or as a gift is honoured in the app (the same account works on iPhone, Android and computer), but the app never links to or mentions web purchases.
>
> The app needs at least 10 GB of free storage to start recording, because a match is about 15 GB an hour at 4K (about 8 GB at 1080p, in Settings).
>
> Settings (the gear on the home screen) chooses when the court is tapped. The default is before recording: tap the four corners on the live camera picture, then Start recording. To review the after-Stop flow described above, choose "After recording" first.
>
> The optional YouTube upload uses Google Sign-In only to authorize uploading to the user's own channel. Analysis runs on the device; the video is never sent to our server. The server sees only the account, the subscription and a random id per match counted toward the free limit.

## Store listing (App Store tab)

| Field | Text |
|---|---|
| Name | Anya Tennis |
| Subtitle (30) | Match recorder & point reels |
| Category | Sports (secondary: Photo & Video) |
| Age rating | 4+ (answer "None" to every content question) |
| Price | Free (with in-app purchases: Anya Premium) |
| Support URL | https://anyatennis.com |
| Marketing URL | https://anyatennis.com |
| Privacy Policy URL | https://nnewihe.github.io/anya/privacy.html (the iPhone section is `#iphone`) |
| Copyright | 2026 ICON Tennis & Pickleball |

**Promotional text (170)**

> Record your match from a tripod, tap the court once after you stop, and get a reel of every point. The analysis runs on your iPhone; your video is never uploaded.

**Description**

> Anya Tennis records your tennis match and cuts out everything that isn't tennis.
>
> Put your iPhone on a tripod behind the baseline and press record. After the match, tap the four corners of the singles court on a frame of the recording. While you play, Anya watches both players, recognises serves at either end, and spots when each point is over. Tap Stop and your highlight reel is ready in moments: every point, in order, without the walking, towel breaks and ball-collecting in between.
>
> • Records in 4K or 1080p, with the full match kept alongside the reel
> • Finds point starts from serves at both ends of the court, and point ends from how the players move
> • Tap the court before you start and the reel is ready seconds after Stop, or tap it after the match on a frame of the recording
> • Interrupted by a call? The recording pauses safely and resumes where it left off
> • Save to Photos, share, or upload to your own YouTube channel
> • Private by design: the analysis runs on your iPhone, and your video never leaves it unless you send it somewhere.
>
> Your first match is free, and one more every 60 days. Anya Premium makes a reel of every match, on iPhone, Android and your computer, with one account: try it free for 14 days, then $4.99 a month or $39.99 a year. Payment is charged to your Apple ID; subscriptions renew automatically unless cancelled at least 24 hours before the end of the period, and can be managed in your App Store account settings. Terms of Use: https://nnewihe.github.io/anya/terms.html
>
> Works on iPhone X and later with iOS 16 or newer. It runs fastest on iPhone XS and later, which have a Neural Engine.

**Keywords (100)**

> tennis,match,recorder,highlights,reel,points,serve,video,tripod,coach,practice,rally,court,camera

**Screenshots:**
- Required: 6.9" (1320×2868 or 2868×1320) and 6.5" (1284×2778 or 2778×1284).
- The app is landscape, so take landscape screenshots of the court taps, recording with the status bar, Finish, and the reel.
- Capture from a phone, or from the iPhone 16 Pro Max / 16 Plus simulators, with `xcrun simctl io booted screenshot`.

## App Privacy (App Store Connect → App Privacy)

Matches `AnyaTennis/Resources/PrivacyInfo.xcprivacy`. Answer **"Yes, we collect data from this app"**, then:

| Data type | Collected | Linked to the user | Tracking | Purpose |
|---|---|---|---|---|
| Contact Info → Email Address | Yes | Yes | No | App Functionality |
| Identifiers → User ID | Yes | Yes | No | App Functionality |
| Purchases → Purchase History | Yes | Yes | No | App Functionality |

Everything else: not collected. Videos, photos, audio, location and usage data stay on the phone (the reel is made on the device). A YouTube upload goes from the device straight to Google at the user's request, and the developer receives nothing. Under Apple's definitions that is not collection by the developer. The privacy policy's `#iphone` section must say the same before submitting.

## Premium: App Store Connect setup checklist

Do these before uploading 0.2.0; the first subscriptions must be submitted with an app version.

1. **Agreements, Tax and Banking:** sign the Paid Apps agreement and fill in bank and tax details. Subscriptions can't be created until this is active.
2. **App Store Small Business Program:** enrol (15% commission).
3. **Subscriptions → subscription group "Anya Premium"** with two auto-renewable subscriptions in the same group:
   - `anya.premium.annual`: 1 year, $39.99 (US base; let Apple derive the other storefronts), display name "Anya Premium (yearly)".
   - `anya.premium.monthly`: 1 month, $4.99, display name "Anya Premium (monthly)".
   - Rank yearly above monthly in the group (the app lists yearly first).
   - Each: localized name and description, and a review screenshot of the paywall (`PaywallView`, landscape).
4. **Introductory offer** on both: Free, 2 weeks, all territories, new subscribers only.
5. **Billing Grace Period:** on, 16 days, for all renewals.
6. **Keys → In-App Purchase:** generate a key (.p8). It goes to Secret Manager as `APPLE_IAP_KEY`, with `APPLE_KEY_ID` and `APPLE_ISSUER_ID`, for the server's `verifyAppleTransaction` (never into the app or the repo).
7. **App Store Server Notifications (V2):** production and sandbox URLs → the `appleNotifications` function (`https://us-central1-anya-tennis-61658.cloudfunctions.net/appleNotifications`). Then "Request a Test Notification" and check the function logs.
8. **Sign in with Apple** is on the App ID (the app's `AnyaTennis.entitlements` asks for it; Automatic signing adds it). **In-App Purchase** is on every App ID by default and needs no entitlement.
9. **App Information:** price "Free"; the App Privacy answers above; the demo account in the review notes.
10. **Sandbox tester** (Users and Access → Sandbox): on TestFlight, test buy with the trial, cancel, refund (`Request a refund` in the StoreKit test or the sandbox account), Restore Purchases, and Delete account.
11. Submit the version with both subscriptions attached ("In-App Purchases and Subscriptions" section of the version page). Aim to submit by about Dec 18; release manually.
