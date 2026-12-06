/**
 * Shared configuration and secret declarations.
 *
 * Secrets are gen-2 `defineSecret` bindings backed by Google Secret Manager,
 * set once with `firebase functions:secrets:set STRIPE_SECRET_KEY`. Never
 * functions.config() (deprecated) and never a .env file — the repo's
 * .gitignore blocks those, but the real reason is that Secret Manager gives
 * per-function access grants and an audit trail.
 *
 * The Admin SDK needs no key here at all: on Cloud Functions it authenticates
 * as the runtime's own service account. That is why no service-account JSON
 * exists anywhere in this repo.
 */
import { defineSecret, defineString } from "firebase-functions/params";

export const STRIPE_SECRET_KEY = defineSecret("STRIPE_SECRET_KEY");
export const STRIPE_WEBHOOK_SECRET = defineSecret("STRIPE_WEBHOOK_SECRET");

/** Stripe Price ids for the two plans. Not secret — they identify a price,
 *  they don't authorize a charge. Set with `firebase functions:config` params
 *  or the FIREBASE_CONFIG env; kept as params so test and live modes differ by
 *  configuration rather than by a code change. */
//
// Every one of these carries an explicit default. A `defineString` with no
// default is not merely undefined at runtime -- it makes the CLI PROMPT for a
// value, which hangs `firebase emulators:start` and `firebase deploy` on an
// interactive question. That is a genuinely confusing failure: the emulator
// reports "valid functions are <nothing>" while actually sitting on a prompt.
// An empty default is safe here because createCheckoutSession already refuses
// with `failed-precondition` when the price is empty.
export const PRICE_ANNUAL = defineString("PRICE_ANNUAL", { default: "" });
export const PRICE_MONTHLY = defineString("PRICE_MONTHLY", { default: "" });

/** Where Stripe sends the browser after checkout. Plain pages on Firebase
 *  Hosting; the desktop app is not watching this redirect (it polls its own
 *  token — see CheckoutPollWorker), so these only need to tell a human what
 *  happened. */
export const SUCCESS_URL = defineString("SUCCESS_URL", {
  default: "https://nnewihe.github.io/anya/",
});
export const CANCEL_URL = defineString("CANCEL_URL", {
  default: "https://nnewihe.github.io/anya/",
});

export const REGION = "us-central1";

/** Days of slack added to a Stripe period end before entitlement lapses.
 *  Covers the gap between a renewal charge and its webhook, so a paying
 *  customer is never locked out for the minutes in between. */
export const ISSUER_SLACK_DAYS = 3;

/** The refund window, in days. Mirrored in desktop/firebase_config.py for
 *  display only — this constant is the one that decides. */
export const REFUND_WINDOW_DAYS = 14;

export const DAY_SECONDS = 24 * 60 * 60;

// ---------------------------------------------------------------------------
// Premium across platforms (free tier, trial, store billing, gifts)
// ---------------------------------------------------------------------------

/** One free match per this many days, rolling, for signed-in accounts
 *  without Premium. Shared across iOS, Android and desktop. */
export const FREE_MATCH_PERIOD_DAYS = 60;

/** The one free trial per account, on whichever platform it is taken. The
 *  stores enforce their own copy (an App Store introductory offer, a Play
 *  `trial-14d` offer); this one is applied to Stripe checkout. */
export const TRIAL_DAYS = 14;

/** App identity, for checking that a store receipt is for THIS app. */
export const APPLE_BUNDLE_ID = "com.build2launch.anyatennis";
export const PLAY_PACKAGE = "com.build2launch.anyatennis";
/** The Play subscription product id (base plans `monthly` / `annual`). */
export const PLAY_SUBSCRIPTION_ID = "premium";

/** App Store Connect's numeric Apple ID for the app (App Information page).
 *  Required by Apple's verifier in Production; 0 until set. */
export const APPLE_APP_ID = defineString("APPLE_APP_ID", { default: "0" });

/** App Store Server API key (In-App Purchase key, .p8 contents), its key id
 *  and the issuer id, from App Store Connect → Users and Access →
 *  Integrations → In-App Purchase. */
export const APPLE_IAP_KEY = defineSecret("APPLE_IAP_KEY");
export const APPLE_KEY_ID = defineString("APPLE_KEY_ID", { default: "" });
export const APPLE_ISSUER_ID = defineString("APPLE_ISSUER_ID", { default: "" });

/** Pub/Sub topic Play's real-time developer notifications publish to. */
export const PLAY_RTDN_TOPIC = "play-billing";

/** One-time Stripe prices for gift codes. */
export const PRICE_GIFT_3 = defineString("PRICE_GIFT_3", { default: "" });
export const PRICE_GIFT_12 = defineString("PRICE_GIFT_12", { default: "" });

/** The public site the gift and redeem pages live on. */
export const SITE_URL = defineString("SITE_URL", {
  default: "https://nnewihe.github.io/anya",
});

/** Origins allowed to call the gift-checkout HTTP endpoint from a browser. */
export const GIFT_ALLOWED_ORIGINS = ["https://nnewihe.github.io", "http://localhost:8000"];
