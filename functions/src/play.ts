/**
 * Google Play subscriptions, verified by us against the Play Developer API --
 * no third-party billing service.
 *
 * Shape mirrors apple.ts: the app reports a purchase token for an instant
 * unlock (verifyPlayPurchase), real-time developer notifications arrive over
 * Pub/Sub (playNotifications), and both end in refreshPlay(), which reads the
 * subscription's CURRENT state from Google rather than trusting the message.
 *
 * Two Play-specific obligations:
 *   * ACKNOWLEDGE. A purchase not acknowledged within three days is refunded
 *     automatically by Google. The app deliberately does not acknowledge --
 *     we do, here, after verifying, so a purchase is never acknowledged for an
 *     account we failed to grant.
 *   * linkedPurchaseToken. A plan change mints a NEW token and links the old
 *     one. Grants are keyed per token (grants.ts grantKey), so the old token's
 *     later EXPIRED cannot revoke the new one; we also mark the old token
 *     superseded so its events are ignored outright.
 *
 * Credentials: none in this repo. The function runs as the project's runtime
 * service account, which is invited in Play Console → Users and permissions
 * with "View financial data" and "Manage orders and subscriptions".
 */
import { createHash } from "crypto";
import { getFirestore } from "firebase-admin/firestore";
import { HttpsError, onCall } from "firebase-functions/v2/https";
import { onMessagePublished } from "firebase-functions/v2/pubsub";
import { logger } from "firebase-functions";
import { androidpublisher, auth } from "@googleapis/androidpublisher";

import {
  DAY_SECONDS, ISSUER_SLACK_DAYS, PLAY_PACKAGE, PLAY_RTDN_TOPIC, PLAY_SUBSCRIPTION_ID, REGION,
} from "./config";
import { deadGrant, setGrant } from "./entitlement";
import { Grant, maskEmail } from "./grants";
import { requireLiveUid, userDoc } from "./callables";
import { claimStoreEvent, releaseStoreEvent } from "./storeEvents";

const BASE_PLANS: Record<string, "a" | "m"> = { annual: "a", monthly: "m" };
const TRIAL_OFFER_ID = "trial-14d";

/** States in which Google wants the subscriber to keep access. */
const LIVE_STATES = new Set([
  "SUBSCRIPTION_STATE_ACTIVE",
  "SUBSCRIPTION_STATE_IN_GRACE_PERIOD",
  // Cancelled but not yet expired: the paid-for period still runs.
  "SUBSCRIPTION_STATE_CANCELED",
]);

let client: ReturnType<typeof androidpublisher> | null = null;
function play() {
  if (!client) {
    client = androidpublisher({
      version: "v3",
      auth: new auth.GoogleAuth({ scopes: ["https://www.googleapis.com/auth/androidpublisher"] }),
    });
  }
  return client;
}

/** Purchase tokens are bearer-ish secrets and too long for a document id. */
export function tokenHash(token: string): string {
  return createHash("sha256").update(token, "utf8").digest("hex").slice(0, 40);
}

/** The obfuscatedAccountId the app sets at purchase: sha256(uid), hex. */
export function playAccountId(uid: string): string {
  return createHash("sha256").update(uid, "utf8").digest("hex");
}

async function refreshPlay(uid: string, token: string): Promise<Grant> {
  const { data: sub } = await play().purchases.subscriptionsv2.get({
    packageName: PLAY_PACKAGE, token,
  });
  const hash = tokenHash(token);
  const item = (sub.lineItems ?? []).find((li) => li.productId === PLAY_SUBSCRIPTION_ID)
    ?? sub.lineItems?.[0];
  const expiry = item?.expiryTime ? Math.floor(Date.parse(item.expiryTime) / 1000) : 0;

  const grant: Grant = LIVE_STATES.has(sub.subscriptionState ?? "") && expiry > 0
    ? {
      active: true,
      until: expiry + ISSUER_SLACK_DAYS * DAY_SECONDS,
      plan: BASE_PLANS[item?.offerDetails?.basePlanId ?? ""] ?? null,
      ref: hash,
    }
    : deadGrant(hash);

  const db = getFirestore();
  // The old token of a plan change is superseded: mark it so its own late
  // notifications are ignored, and retire its grant.
  if (sub.linkedPurchaseToken) {
    const oldHash = tokenHash(sub.linkedPurchaseToken);
    await db.doc(`playTokens/${oldHash}`).set({ supersededBy: hash }, { merge: true });
    await setGrant(uid, "google", deadGrant(oldHash), {}, true);
  }

  const user = await userDoc(uid);
  const tookTrial = item?.offerDetails?.offerId === TRIAL_OFFER_ID;
  await setGrant(uid, "google", grant, {
    playStatus: { tokenHash: hash, state: sub.subscriptionState ?? null, test: !!sub.testPurchase },
    ...(tookTrial && !user.trialUsedAt ? { trialUsedAt: Math.floor(Date.now() / 1000) } : {}),
  }, true);

  // Acknowledge AFTER the grant is written: an un-acknowledged purchase is
  // refunded by Google in 3 days, which is the right outcome if we failed.
  if (sub.acknowledgementState === "ACKNOWLEDGEMENT_STATE_PENDING" && grant.active) {
    await play().purchases.subscriptions.acknowledge({
      packageName: PLAY_PACKAGE,
      subscriptionId: item?.productId ?? PLAY_SUBSCRIPTION_ID,
      token,
      requestBody: {},
    });
    logger.info("play purchase acknowledged", { uid, tokenHash: hash });
  }
  return grant;
}

/** Called by the Android app after a purchase, and on resume for any
 *  purchase it still holds. */
export const verifyPlayPurchase = onCall({ region: REGION }, async (request) => {
  const uid = await requireLiveUid(request.auth);
  const token = String(request.data?.purchaseToken ?? "");
  if (!token || token.length > 4096) {
    throw new HttpsError("invalid-argument", "Expected a purchase token.");
  }
  const hash = tokenHash(token);
  const db = getFirestore();

  // Ownership, strongest link first: an existing token link, then the
  // obfuscated account id the app attached at purchase.
  const link = await db.doc(`playTokens/${hash}`).get();
  let owner: string | null = link.exists ? (link.data()!.uid as string) : null;
  if (!owner) {
    let sub;
    try {
      ({ data: sub } = await play().purchases.subscriptionsv2.get({ packageName: PLAY_PACKAGE, token }));
    } catch (err) {
      logger.warn("play token failed lookup", { uid, err: String(err) });
      throw new HttpsError("permission-denied", "That purchase couldn't be verified with Google Play.");
    }
    const obfuscated = sub.externalAccountIdentifiers?.obfuscatedExternalAccountId;
    if (obfuscated && obfuscated !== playAccountId(uid)) {
      const q = await db.collection("users").where("playAccountId", "==", obfuscated).limit(1).get();
      owner = q.empty ? "unknown" : q.docs[0].id;
    }
  }
  if (owner && owner !== uid) {
    const other = owner === "unknown" ? {} : await userDoc(owner);
    throw new HttpsError(
      "already-exists",
      "This Google Play subscription belongs to another Anya account.",
      { maskedEmail: maskEmail((other as Record<string, any>).email) }
    );
  }

  await db.doc(`playTokens/${hash}`).set(
    { uid, token, linkedAt: Math.floor(Date.now() / 1000) }, { merge: true }
  );
  await db.doc(`users/${uid}`).set({ playAccountId: playAccountId(uid) }, { merge: true });

  const grant = await refreshPlay(uid, token);
  const user = await userDoc(uid);
  logger.info("play purchase verified", { uid, active: grant.active });
  return { entitlement: user.entitlement };
});

/** Real-time developer notifications. Play Console → Monetization setup →
 *  topic `projects/<project>/topics/play-billing`, with
 *  google-play-developer-notifications@system.gserviceaccount.com as a
 *  publisher on it. */
export const playNotifications = onMessagePublished(
  // retry: a thrown error redelivers the message instead of dropping it.
  { topic: PLAY_RTDN_TOPIC, region: REGION, retry: true },
  async (event) => {
    const msg = event.data.message;
    const body = msg.json as {
      packageName?: string;
      subscriptionNotification?: { notificationType?: number; purchaseToken?: string };
      voidedPurchaseNotification?: { purchaseToken?: string };
      testNotification?: unknown;
    };
    if (body.testNotification) {
      logger.info("play test notification received");
      return;
    }
    if (body.packageName && body.packageName !== PLAY_PACKAGE) return;

    const token = body.subscriptionNotification?.purchaseToken
      ?? body.voidedPurchaseNotification?.purchaseToken;
    if (!token) return;

    const id = `play_${msg.messageId}`;
    if (!(await claimStoreEvent(id, String(body.subscriptionNotification?.notificationType ?? "voided")))) {
      return;
    }

    try {
      const link = await getFirestore().doc(`playTokens/${tokenHash(token)}`).get();
      if (!link.exists) {
        // The app has not reported this purchase yet; it will on next resume,
        // and verification is what links (and acknowledges) it.
        logger.warn("play notification for an unlinked token", { tokenHash: tokenHash(token) });
        return;
      }
      if (link.data()!.supersededBy) return;
      const grant = await refreshPlay(link.data()!.uid, token);
      logger.info("play notification applied", {
        uid: link.data()!.uid,
        type: body.subscriptionNotification?.notificationType ?? "voided",
        active: grant.active,
      });
    } catch (err) {
      // Throwing makes Pub/Sub redeliver; release the claim so it can apply.
      await releaseStoreEvent(id);
      throw err;
    }
  }
);
