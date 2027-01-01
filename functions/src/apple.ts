/**
 * App Store subscriptions (StoreKit 2), verified by us with Apple's own
 * library -- no third-party billing service.
 *
 * Two ways in, one way to decide:
 *   * verifyAppleTransaction -- the iPhone app sends the signed transaction
 *     right after a purchase or restore, so the account unlocks at once.
 *   * appleNotifications -- App Store Server Notifications V2: renewals,
 *     billing problems, expiry, refunds, revocations, whether or not the app
 *     is ever opened again.
 * Both end in refreshApple(), which asks the App Store Server API for the
 * subscription's CURRENT status rather than trusting whichever signed payload
 * happened to arrive. Out-of-order delivery therefore cannot regress anything.
 *
 * Ownership: an App Store subscription belongs to exactly one Anya account.
 * appleTx/{originalTransactionId} records which. A second account presenting
 * the same subscription is refused with a hint at the owner's email -- never
 * silently moved, which is how two people end up sharing one subscription.
 *
 * Apple's root certificates are NOT fetched at runtime; they ship in
 * functions/certs/ (see scripts/fetch_apple_roots.sh) so a verifier cannot be
 * pointed at an attacker's chain by a network trick.
 */
import { readdirSync, readFileSync } from "fs";
import { join } from "path";
import { getFirestore } from "firebase-admin/firestore";
import { HttpsError, onCall, onRequest } from "firebase-functions/v2/https";
import { logger } from "firebase-functions";
import {
  AppStoreServerAPIClient, Environment, JWSTransactionDecodedPayload, OfferDiscountType,
  OfferType, SignedDataVerifier, Status,
} from "@apple/app-store-server-library";

import {
  APPLE_APP_ID, APPLE_BUNDLE_ID, APPLE_IAP_KEY, APPLE_ISSUER_ID, APPLE_KEY_ID, DAY_SECONDS,
  ISSUER_SLACK_DAYS, REGION,
} from "./config";
import { deadGrant, setGrant } from "./entitlement";
import { Grant, maskEmail } from "./grants";
import { requireLiveUid, userDoc } from "./callables";
import { claimStoreEvent, releaseStoreEvent } from "./storeEvents";

const PRODUCTS: Record<string, "a" | "m"> = {
  "anya.premium.annual": "a",
  "anya.premium.monthly": "m",
};

function appleRoots(): Buffer[] {
  const dir = join(__dirname, "..", "certs");
  let files: string[] = [];
  try {
    files = readdirSync(dir).filter((f) => f.endsWith(".cer"));
  } catch {
    // fall through to the error below
  }
  if (!files.length) {
    throw new Error("No Apple root certificates in functions/certs -- run scripts/fetch_apple_roots.sh");
  }
  return files.map((f) => readFileSync(join(dir, f)));
}

const verifiers = new Map<string, SignedDataVerifier>();
function verifier(env: Environment): SignedDataVerifier {
  let v = verifiers.get(env);
  if (!v) {
    const appId = Number(APPLE_APP_ID.value()) || undefined;
    // Online (OCSP) checks on: a revoked Apple intermediate must fail closed.
    v = new SignedDataVerifier(appleRoots(), true, env, APPLE_BUNDLE_ID,
      env === Environment.PRODUCTION ? appId : undefined);
    verifiers.set(env, v);
  }
  return v;
}

function apiClient(env: Environment): AppStoreServerAPIClient {
  return new AppStoreServerAPIClient(
    APPLE_IAP_KEY.value(), APPLE_KEY_ID.value(), APPLE_ISSUER_ID.value(), APPLE_BUNDLE_ID, env
  );
}

/** Decode without trusting, only to learn which environment's verifier to
 *  use. The real verification follows immediately with that verifier. */
function peekEnvironment(jws: string): Environment {
  try {
    const payload = JSON.parse(Buffer.from(jws.split(".")[1], "base64url").toString("utf8"));
    const env = payload.environment ?? payload.data?.environment;
    if (env === Environment.SANDBOX || env === Environment.XCODE) return Environment.SANDBOX;
  } catch {
    // treat as production; verification will reject garbage anyway
  }
  return Environment.PRODUCTION;
}

/** Which Anya account owns this subscription, by the strongest link we have. */
async function ownerOf(
  originalTransactionId: string,
  appAccountToken: string | undefined
): Promise<string | null> {
  const db = getFirestore();
  const link = await db.doc(`appleTx/${originalTransactionId}`).get();
  if (link.exists) return link.data()!.uid as string;
  if (appAccountToken) {
    const q = await db.collection("users").where("appAccountToken", "==", appAccountToken).limit(1).get();
    if (!q.empty) return q.docs[0].id;
  }
  return null;
}

/**
 * Ask Apple for the subscription's current state and write it as this
 * account's grant. Returns the grant written.
 */
async function refreshApple(uid: string, originalTransactionId: string, env: Environment): Promise<Grant> {
  const status = await apiClient(env).getAllSubscriptionStatuses(originalTransactionId);
  const v = verifier(env);

  let latest: { status: number; tx: JWSTransactionDecodedPayload; graceUntil?: number } | null = null;
  for (const group of status.data ?? []) {
    for (const item of group.lastTransactions ?? []) {
      if (item.originalTransactionId !== originalTransactionId || !item.signedTransactionInfo) continue;
      const tx = await v.verifyAndDecodeTransaction(item.signedTransactionInfo);
      const renewal = item.signedRenewalInfo
        ? await v.verifyAndDecodeRenewalInfo(item.signedRenewalInfo)
        : undefined;
      latest = { status: Number(item.status), tx, graceUntil: renewal?.gracePeriodExpiresDate };
    }
  }
  if (!latest) throw new Error(`no status for originalTransactionId ${originalTransactionId}`);

  const { tx } = latest;
  // ACTIVE, and BILLING_GRACE_PERIOD (Apple is still retrying the card and has
  // told us to keep the service on). BILLING_RETRY without grace, EXPIRED and
  // REVOKED all mean no access.
  const live = latest.status === Status.ACTIVE || latest.status === Status.BILLING_GRACE_PERIOD;
  const endMs = latest.status === Status.BILLING_GRACE_PERIOD && latest.graceUntil
    ? latest.graceUntil
    : (tx.expiresDate ?? 0);

  const grant: Grant = live && !tx.revocationDate
    ? {
      active: true,
      until: Math.floor(endMs / 1000) + ISSUER_SLACK_DAYS * DAY_SECONDS,
      plan: PRODUCTS[tx.productId ?? ""] ?? null,
      ref: originalTransactionId,
    }
    : deadGrant(originalTransactionId);

  const tookTrial =
    tx.offerType === OfferType.INTRODUCTORY_OFFER &&
    tx.offerDiscountType === OfferDiscountType.FREE_TRIAL;

  const user = await userDoc(uid);
  await setGrant(uid, "apple", grant, {
    appleStatus: { originalTransactionId, status: latest.status, environment: env },
    ...(tookTrial && !user.trialUsedAt ? { trialUsedAt: Math.floor(Date.now() / 1000) } : {}),
  }, true);
  return grant;
}

/** Called by the iPhone app after a purchase, a restore, or any
 *  Transaction.updates delivery. */
export const verifyAppleTransaction = onCall(
  { region: REGION, secrets: [APPLE_IAP_KEY] },
  async (request) => {
    const uid = await requireLiveUid(request.auth);
    const jws = String(request.data?.jws ?? "");
    if (!jws || jws.split(".").length !== 3) {
      throw new HttpsError("invalid-argument", "Expected a signed transaction.");
    }

    const env = peekEnvironment(jws);
    let tx: JWSTransactionDecodedPayload;
    try {
      tx = await verifier(env).verifyAndDecodeTransaction(jws);
    } catch (err) {
      logger.warn("apple transaction failed verification", { uid, err: String(err) });
      throw new HttpsError("permission-denied", "That purchase couldn't be verified with Apple.");
    }
    const otid = tx.originalTransactionId;
    if (!otid || !PRODUCTS[tx.productId ?? ""]) {
      throw new HttpsError("invalid-argument", "That isn't an Anya Premium purchase.");
    }

    const owner = await ownerOf(otid, tx.appAccountToken);
    if (owner && owner !== uid) {
      const other = await userDoc(owner);
      throw new HttpsError(
        "already-exists",
        "This App Store subscription belongs to another Anya account.",
        { maskedEmail: maskEmail(other.email) }
      );
    }

    await getFirestore().doc(`appleTx/${otid}`).set(
      { uid, environment: env, linkedAt: Math.floor(Date.now() / 1000) }, { merge: true }
    );
    const grant = await refreshApple(uid, otid, env);
    const user = await userDoc(uid);
    logger.info("apple transaction verified", { uid, active: grant.active, env });
    return { entitlement: user.entitlement };
  }
);

/** App Store Server Notifications V2. Set this function's URL for both
 *  Production and Sandbox in App Store Connect → App Information. */
export const appleNotifications = onRequest(
  { region: REGION, secrets: [APPLE_IAP_KEY] },
  async (req, res) => {
    const signedPayload = req.body?.signedPayload;
    if (typeof signedPayload !== "string") {
      res.status(400).send("expected signedPayload");
      return;
    }

    const env = peekEnvironment(signedPayload);
    let note;
    try {
      note = await verifier(env).verifyAndDecodeNotification(signedPayload);
    } catch (err) {
      logger.warn("apple notification failed verification", { err: String(err) });
      res.status(400).send("invalid signature");
      return;
    }

    const id = `apple_${note.notificationUUID}`;
    if (!(await claimStoreEvent(id, String(note.notificationType)))) {
      res.status(200).send("already processed");
      return;
    }

    try {
      if (note.notificationType === "TEST" || !note.data?.signedTransactionInfo) {
        logger.info("apple notification without a transaction", { type: note.notificationType });
        res.status(200).send("ok");
        return;
      }
      const tx = await verifier(env).verifyAndDecodeTransaction(note.data.signedTransactionInfo);
      const otid = tx.originalTransactionId!;
      const uid = await ownerOf(otid, tx.appAccountToken);
      if (!uid) {
        // A purchase whose app never reached verifyAppleTransaction (killed
        // mid-purchase). The next launch's Transaction.updates links it.
        logger.warn("apple notification for an unlinked subscription", {
          otid, type: note.notificationType,
        });
        res.status(200).send("unlinked");
        return;
      }
      if (!(await getFirestore().doc(`appleTx/${otid}`).get()).exists) {
        await getFirestore().doc(`appleTx/${otid}`).set(
          { uid, environment: env, linkedAt: Math.floor(Date.now() / 1000) }
        );
      }
      const grant = await refreshApple(uid, otid, env);
      logger.info("apple notification applied", {
        uid, type: note.notificationType, subtype: note.subtype, active: grant.active,
      });
      res.status(200).send("ok");
    } catch (err) {
      // Release the claim so Apple's retry actually retries.
      await releaseStoreEvent(id);
      logger.error("apple notification failed", { id, err: String(err) });
      res.status(500).send("handler error");
    }
  }
);
