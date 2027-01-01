/**
 * Delete the account -- required in-app by App Store guideline 5.1.1(v) and
 * by Google Play's account-deletion policy (which also wants a web route:
 * www/delete-account.html calls this same function).
 *
 * What we can end, we end: a Stripe subscription is cancelled immediately.
 * What we cannot: an App Store or Play subscription is the user's contract
 * with Apple or Google, and only they (or the user) can cancel it. We return
 * which store it was so the app can say "cancel it in Settings" with the link.
 *
 * Gift codes the user redeemed stay `redeemed` (the code is spent); gift
 * orders they BOUGHT are kept for tax records but carry no uid.
 */
import { getAuth } from "firebase-admin/auth";
import { getFirestore } from "firebase-admin/firestore";
import { onCall } from "firebase-functions/v2/https";
import { logger } from "firebase-functions";

import { REGION, STRIPE_SECRET_KEY } from "./config";
import { requireUid, userDoc } from "./callables";
import { emailHash } from "./grandfather";
import { isUserNotFound } from "./liveAccount";
import { cancelSubscription } from "./stripeClient";

export const deleteAccount = onCall(
  { region: REGION, secrets: [STRIPE_SECRET_KEY] },
  async (request) => {
    const uid = requireUid(request.auth);
    const db = getFirestore();
    const userRef = db.doc(`users/${uid}`);
    const user = await userDoc(uid);
    const now = Math.floor(Date.now() / 1000);

    const sub = user.subscription;
    if (sub?.id && !["canceled", "incomplete_expired"].includes(sub.status)) {
      try {
        await cancelSubscription(sub.id);
      } catch (err) {
        // Do not leave a paying subscription behind a deleted account: stop.
        logger.error("deleteAccount: stripe cancel failed", { uid, err: String(err) });
        throw err;
      }
    }

    let storeSubscription: "apple" | "google" | null = null;
    for (const [key, g] of Object.entries((user.grants ?? {}) as Record<string, any>)) {
      if (g?.active && g.until > now) {
        if (key.startsWith("apple")) storeSubscription = "apple";
        if (key.startsWith("google")) storeSubscription = "google";
      }
    }

    // Store links: remove them so a fresh account can claim the subscription.
    const batch = db.batch();
    for (const col of ["appleTx", "playTokens"]) {
      const q = await db.collection(col).where("uid", "==", uid).get();
      q.docs.forEach((d) => batch.delete(d.ref));
    }
    batch.delete(userRef);
    // Tombstone, keyed by hashed email: a new account on the same address must
    // not get a second trial, free match or refund. Nothing else is kept.
    const email = user.email ?? request.auth!.token.email;
    if (email) {
      // Merged, and only what was actually used: a retry finds an empty
      // document, and blanks must not replace what the first attempt kept.
      batch.set(db.doc(`deletedAccounts/${emailHash(email)}`), {
        ...(user.trialUsedAt ? { trialUsedAt: user.trialUsedAt } : {}),
        ...(user.refundUsed ? { refundUsed: true } : {}),
        ...(user.freeMatch
          ? { freeMatch: { lastAt: user.freeMatch.lastAt, matchId: "deleted", platform: "deleted" } }
          : {}),
        deletedAt: now,
      }, { merge: true });
    }
    await batch.commit();

    try {
      await getAuth().deleteUser(uid);
    } catch (err) {
      if (!isUserNotFound(err)) throw err;   // already gone: a repeated call
    }
    // Once more, now that nothing can pass the accountExists check: the Stripe
    // webhook for the cancellation above can land between the two deletes.
    await userRef.delete();
    logger.info("account deleted", { uid, storeSubscription });
    return { ok: true, storeSubscription };
  }
);
