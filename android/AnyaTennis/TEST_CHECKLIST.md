# Release check: Anya Tennis for Android

Run this before every Play upload. Most of it runs on the emulator; the rows marked **phone** need a real phone. Record each run's results in the release PR.

## Emulator setup

- AVD `BeWell_Pixel` (Google Play image, landscape app). Boot: `~/Library/Android/sdk/emulator/emulator -avd BeWell_Pixel -gpu host -no-snapshot-save -no-boot-anim`. Use `-gpu host`: with the default software GL the replay stalls ("Dropping frame that's going backward in time").
- Replay clips are already on it in `/data/local/tmp`: `short.mp4` (1080p60, 20 s) and `snip22_30s.mp4` (4K, 30 s).
- A replay stands in for the camera. The emulator's camera can't record 1080p or 4K at 30 fps.
  ```bash
  adb shell am start -n com.build2launch.anyatennis/.app.MainActivity --es replay /data/local/tmp/short.mp4 --es corners 113.5456005767714,325.76360510624295,848.6848753881443,326.627948102998,559.5189519416641,86.64926160107782,406.9524274413236,87.38956551617405 --ef speed 1
  ```
- The debug build needs `app/google-services.json` (gitignored, see PLAY_STORE.md). The debug key's SHA-1 is registered in Firebase, so Google sign-in works once the emulator has a Google account.
- Use a throwaway email/password account for the signed-in rows, and delete it with the app's own Delete account at the end (row 8.4).

## 1. Install and first launch

| # | Check | Expect |
|---|---|---|
| 1.1 | Fresh install (`adb uninstall` first), launch | Splash, then Home: "Start a match", "My matches", the gear, the account icon. No crash. |
| 1.2 | Rotate the emulator | The app stays landscape. |
| 1.3 | Start a match with no camera permission | The permission prompt shows. Denying it shows a message, not a crash. |

## 2. Settings

| # | Check | Expect |
|---|---|---|
| 2.1 | Open Settings | Mark the court (Before / After) and Recording quality (4K / 1080p, only the sizes the camera can do; both while the camera hasn't answered). |
| 2.2 | Change both, leave, reopen; also force-stop and relaunch | The choices are kept. |
| 2.3 | Back | Home. |

## 3. Signed out

| # | Check | Expect |
|---|---|---|
| 3.1 | Replay with court before, signed out | Records. After Stop: "Your match is saved. Sign in to make its reel." The match is in My matches. |
| 3.2 | Make the reel from that match | Goes to Sign in. |

## 4. Sign in

| # | Check | Expect |
|---|---|---|
| 4.1 | Create an account with email/password | Signed in; "We'll email you a link to confirm your address." |
| 4.2 | Sign out, sign in with a wrong password | "The email or password is wrong." |
| 4.3 | Sign in with the right password | Signed in; the account icon shows it. |
| 4.4 | Continue with Google (no Google account on the device) | Google's add-account page opens; backing out returns to Sign in silently, no raw error. |
| 4.5 | Continue with Google with a Google account **(phone, Play build)** | Signed in. |
| 4.6 | Forgot? with the account's email | "We've emailed a link to reset your password." |
| 4.7 | Make a reel with an unconfirmed email/password account | The match waits in My matches: "Confirm your email to make the reel…", and Account (Resend link) opens. It does not vanish from the list. |

## 5. Match, court before recording (live analysis)

| # | Check | Expect |
|---|---|---|
| 5.1 | Replay `short.mp4`, court before, signed in | Records; the master encoder is logged (`AnyaMaster`); the reel follows Stop within seconds. |
| 5.2 | Finish screen | "The reel is ready" (or "No reel: no points were found."), Open the reel, Save info. |
| 5.3 | Open the reel | It plays. |
| 5.4 | Save to the Gallery, Share | Saves (shows up in Photos); the share sheet opens. |

## 6. Match, court after Stop

| # | Check | Expect |
|---|---|---|
| 6.1 | Settings → Mark the court: After; replay | Records without corners. After Stop: "Tap the court". |
| 6.2 | From My matches: Finish, tap the four corners, Make the reel | Prompts walk near-left, near-right, far-right, far-left; the outline lands on the court; then the account check and a reel or "no points". |
| 6.3 | The free limit (1 reel per 60 days), confirmed account | The second reel asks for Premium (Paywall). Needs a confirmed email or a Google account. |

## 7. My matches

| # | Check | Expect |
|---|---|---|
| 7.1 | List | Every match, newest first, with a state. |
| 7.2 | Open a match | Detail: reel, points, Match info (Save info), Save reel / full recording to the Gallery, Share the reel, Delete match. |
| 7.3 | Delete match, confirm | Gone from the list and the disk. |
| 7.4 | Kill the app mid-replay, relaunch | "N matches need finishing"; the match can be finished. |

## 8. Account

| # | Check | Expect |
|---|---|---|
| 8.1 | Account screen | Email, plan (Free), Use on a computer, Sign out, Delete account. |
| 8.2 | Paywall | Prices load from Play, or a clear message where Play can't sell (emulator debug build). Restore purchases doesn't crash. |
| 8.3 | Sign out | Signed out; Home shows the sign-in icon. |
| 8.4 | Sign in, Delete account, confirm | "Account deleted", then signed out. Signing in again with that email fails ("The email or password is wrong."). |

## 9. Phone only

| # | Check | Expect |
|---|---|---|
| 9.1 | **(phone)** Live camera preview | Upright, the right shape, moves with the phone. |
| 9.2 | **(phone)** Record a real match, court before | Records (no encoder error), reel after Stop. |
| 9.3 | **(phone)** Screen off / a call mid-recording | Keeps recording, or pauses safely and resumes. |

## 10. The bundle

| # | Check | Expect |
|---|---|---|
| 10.1 | `./gradlew :app:bundleRelease` | Builds; refuses without `pose.tflite` or `google-services.json`. |
| 10.2 | `unzip -l app-release.aab \| grep tflite` | `base/assets/pose.tflite`. |
| 10.3 | `keytool -printcert -jarfile app-release.aab` | The upload key (Build 2 Launch). |
| 10.4 | versionCode | Higher than any build already uploaded. |

## Run log

### 0.2.6 (13), 2026-12-23, emulator (debug build, `-gpu host`)

Passed: 1.1–1.3, 2.1–2.3, 3.1, 4.1–4.4, 4.6, 4.7, 5.2–5.4, 6.1, 6.2, 7.1–7.4, 8.1–8.4.
Not run: 4.5 and 9.x (phone), 5.1 (court-before reels were refused by the email gate; the court-after replay made the reel), 6.3 (needs a confirmed account).
Fixed during the run: the paywall spun forever without Play; Restore purchases never returned without Play; an unconfirmed email's match got a generic "couldn't check your account" and, once given its own reason, vanished from My matches.
