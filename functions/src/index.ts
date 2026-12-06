/**
 * Accounts, billing and entitlements for Anya Tennis on desktop, iPhone and
 * Android: Stripe (desktop + gifts), the App Store and Google Play all feed
 * one entitlement per account (see entitlement.ts and grants.ts).
 *
 * Node rather than Python on purpose: stripe-node is the best-maintained SDK,
 * and this repo's Python is a 2 GB ML stack pinned to exact versions in
 * desktop/constraints-windows.txt. Keeping the two dependency graphs apart is
 * worth more than running one language.
 *
 * The desktop client (desktop/auth.py, desktop/entitlement.py) never writes to
 * Firestore and never talks to Stripe. It reads its own user document, calls
 * the callables here, and trusts the custom claim these functions mint.
 */
import { initializeApp } from "firebase-admin/app";

initializeApp();

export {
  createCheckoutSession,
  createPortalSession,
  getEntitlement,
  cancelAndRefund,
  revokeSessions,
} from "./callables";

export { claimMatch } from "./quota";
export { deleteAccount } from "./account";
export { verifyAppleTransaction, appleNotifications } from "./apple";
export { verifyPlayPurchase, playNotifications } from "./play";
export { createGiftCheckout, redeemGiftCode, sendScheduledGifts } from "./gifts";

export { stripeWebhook } from "./webhook";
export { onUserCreated } from "./grandfather";
