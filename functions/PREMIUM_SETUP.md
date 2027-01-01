# Premium on every platform — setup and launch runbook

The code for this is in `src/`. This page is the part only a human can do:
console settings, keys, and the order to switch things on. Read
`STRIPE_SETUP.md` first; everything there still applies.

## How the pieces fit

```
 Stripe (desktop subs, gifts) ─┐
 App Store (iPhone subs)  ─────┼─► setGrant(source) ─► recomputeEntitlement ─► users/{uid}.entitlement
 Google Play (Android subs) ───┤                                              + claim {ent, entExp, pl}
 gift codes / comps ───────────┘
```

- An account can hold grants from several sources at once. Its Premium runs
  until the latest live grant ends. A Stripe cancellation therefore no longer
  touches a live App Store subscription.
- `claimMatch` is the free tier: one match per rolling 60 days for accounts
  without Premium, shared by all three platforms.
- `getEntitlement` now also returns `source`, `manageUrl`, `trialUsed`,
  `freeMatch` and `appAccountToken`.

New functions:
- `claimMatch` and `deleteAccount`
- `verifyAppleTransaction` and `appleNotifications`
- `verifyPlayPurchase` and `playNotifications`
- `createGiftCheckout`, `redeemGiftCode` and `sendScheduledGifts`

## 1. Stripe

All of this in the sandbox first, then again in live.

1. **Trial.** Nothing to configure. `createCheckoutSession` adds
   `trial_period_days: 14` unless the account has already had a trial
   (`users.trialUsedAt`) on any platform.
2. **Gift products.** Create a product named "Anya Premium gift" with two
   **one-time** prices: 3 months at $12 and 12 months at $40. Put their
   price ids in params `PRICE_GIFT_3` and `PRICE_GIFT_12`, the same way as
   `PRICE_ANNUAL` and `PRICE_MONTHLY` (see `STRIPE_SETUP.md`). Until they are
   set, gift.html answers "Gifts aren't on sale yet."
3. **Webhook events.** Add `charge.refunded` if it isn't already selected.
   `checkout.session.completed` already covers gifts.

## 2. Email (gift delivery)

Install the **Trigger Email from Firestore** extension:

```bash
firebase ext:install firebase/firestore-send-email
```

Configure it with:
- collection `mail`
- SMTP from Postmark, SendGrid or Resend
- a from-address on your domain, with SPF and DKIM set up so gift emails
  don't land in spam

Test it by redeeming a sandbox gift purchase end to end.

## 3. App Store (iPhone)

1. App Store Connect → Business: sign the **Paid Apps agreement**, then add
   bank and tax details. In-app purchases can't be created until this is
   done.
2. Apply to the **App Store Small Business Program**, which cuts commission
   from 30% to 15%.
3. Create the subscription:
   - App → Subscriptions → group **"Anya Premium"**
   - Products `anya.premium.monthly` ($4.99) and `anya.premium.annual`
     ($39.99)
   - On each product, add an **introductory offer**: Free, 2 weeks
   - Add a localized display name and description, plus a paywall
     screenshot for review
4. App → App Information → **Billing Grace Period**: on, 16 days, all
   renewals.
5. Users and Access → Integrations → **In-App Purchase** → generate a key.
   Then:

   ```bash
   firebase functions:secrets:set APPLE_IAP_KEY < SubscriptionKey_XXXX.p8
   ```

   Set params `APPLE_KEY_ID`, `APPLE_ISSUER_ID`, and `APPLE_APP_ID` (the
   numeric Apple ID on the App Information page).
6. Run `./scripts/fetch_apple_roots.sh`. Check the printed fingerprints
   against apple.com/certificateauthority, then commit `certs/*.cer`.
7. App Information → **App Store Server Notifications**:
   - Version 2, for both Production and Sandbox
   - URL `https://us-central1-anya-tennis-61658.cloudfunctions.net/appleNotifications`
   - After deploying, press "Request a Test Notification" and look for
     "apple notification without a transaction" in the logs.

## 4. Google Play (Android)

1. Play Console → **Payments profile**: set it up and link it.
2. Monetize → Subscriptions → create **`premium`** with:
   - base plans `monthly` ($4.99, auto-renewing) and `annual` ($39.99)
   - on each base plan, an offer `trial-14d`: free trial of 14 days,
     eligibility "Never had this subscription"
3. Google Cloud console, project `anya-tennis-61658`:

   ```bash
   gcloud pubsub topics create play-billing
   gcloud pubsub topics add-iam-policy-binding play-billing \
     --member=serviceAccount:google-play-developer-notifications@system.gserviceaccount.com \
     --role=roles/pubsub.publisher
   ```

   Then Play Console → Monetization setup → Real-time developer
   notifications: topic `projects/anya-tennis-61658/topics/play-billing`,
   **Send test notification**.
4. Play Console → Users and permissions → **Invite** the functions' runtime
   service account. Find it in Cloud console → Cloud Run → any function →
   Security. It usually ends in `-compute@developer.gserviceaccount.com`.
   Give it two app permissions:
   - "View financial data"
   - "Manage orders and subscriptions"

   No key file is needed. Permission can take up to 24 hours to take
   effect; until then verification fails with 401.
5. Setup → License testing: add your tester Gmail addresses so they can buy
   with test cards.

## 5. Deploy

```bash
npm test            # unit tests for grants, quota and gift codes
firebase deploy --only firestore:rules,firestore:indexes,functions
```

The `giftOrders` index has to finish building before `sendScheduledGifts`
can query it. That takes a few minutes, and the console shows progress.

## 6. Checks before taking money

- [ ] Stripe sandbox, desktop: checkout shows "14 days free". The account
      is entitled during the trial. Refund is **not** offered during the
      trial, and is offered after the first real charge.
- [ ] Stripe sandbox, gift:
  - gift.html → pay → buyer email with code and PDF
  - redeem.html → the account gains 3 months
  - the desktop app shows Premium after a token refresh
  - refund the gift in the dashboard → an unredeemed code turns `void`
- [ ] App Store sandbox, from TestFlight with a Sandbox Apple ID: buy annual
      with the trial, then check `users/{uid}.grants["apple:…"]` and
      `trialUsedAt`. Cancel in Settings, confirm EXPIRED arrives, and the
      grant goes inactive.
- [ ] Play license tester:
  - buy monthly
  - Order management shows it **acknowledged** (without that, Google
    refunds after 3 days)
  - upgrade to annual: the old token is marked `supersededBy`, and the
    account stays entitled
- [ ] Cross-platform: subscribe on iPhone, set a password in Account, then
      sign in on desktop. It shows Premium "billed through the App Store",
      with no Subscribe button.
- [ ] Free tier: use the free match on Android. Desktop and iPhone then show
      "Next free match …" and refuse a second reel.
- [ ] deleteAccount, then sign up again with the same email: no second
      trial or free match.

## 7. Physical gift cards

```bash
npm run build
node scripts/mint_gift_batch.js mint HOLIDAY26-<CLUB> 3 200 > <club>.csv
```

Send the CSV to the printer for scratch-off cards. The CSV is the only
plaintext copy of the codes, so keep it in the password manager. When the
club pays:

```bash
node scripts/mint_gift_batch.js activate HOLIDAY26-<CLUB>
```

If cards are lost before activation, `void` the batch. To order printed
cards by Christmas, order by about Dec 12.
