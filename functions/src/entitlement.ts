/**
 * The single place entitlement is granted or revoked.
 *
 * Payment sources (the Stripe webhook, the App Store and Play handlers, gift
 * redemption, comps) never write `entitlement` themselves. Each calls
 * setGrant() with ITS OWN grant, and recomputeEntitlement() derives the
 * account's entitlement from all of them (grants.ts) and mints the claim.
 *
 * Two writes still have to stay in step -- the Firestore document (what the
 * account screens read) and the custom claim (what the apps trust offline) --
 * and this file is the only one that makes either.
 */
import { getAuth } from "firebase-admin/auth";
import { getFirestore } from "firebase-admin/firestore";
import { logger } from "firebase-functions";
import { DAY_SECONDS, ISSUER_SLACK_DAYS } from "./config";
import {
  deriveEntitlement, Entitlement, Grant, grantKey, GrantSource, pruneGrants, withLegacyGrant,
} from "./grants";
import { accountExists, isUserNotFound } from "./liveAccount";

export type { Entitlement } from "./grants";

/** Stripe statuses that should keep the app working.
 *
 *  `past_due` is deliberately included: Stripe retries a failed card for days,
 *  and cutting someone off the moment the first attempt fails would lock out a
 *  paying customer over an expired card they are about to update. Entitlement
 *  lapses naturally when `until` passes instead. */
const LIVE_STATUSES = new Set(["active", "trialing", "past_due"]);

export function stripeGrant(
  sub: { status: string; current_period_end: number; id: string },
  plan: "a" | "m" | null
): Grant {
  return {
    active: LIVE_STATUSES.has(sub.status),
    until: sub.current_period_end + ISSUER_SLACK_DAYS * DAY_SECONDS,
    plan,
    ref: sub.id,
  };
}

export function deadGrant(ref: string | null = null): Grant {
  return { active: false, until: 0, plan: null, ref };
}

/** "a" | "m" from a Stripe price id, or null if it is neither of ours. */
export function planOf(priceId: string, annual: string, monthly: string): "a" | "m" | null {
  if (priceId && priceId === annual) return "a";
  if (priceId && priceId === monthly) return "m";
  return null;
}

/**
 * Write one source's grant, recompute, and mint the claim.
 *
 * `keyed` puts the source's ref in the map key (see grants.grantKey). Stripe,
 * gift, comp and grandfathered hold one grant per account; App Store and Play
 * hold one per subscription, because a superseded Play token or a second Apple
 * subscription must not overwrite the live one.
 *
 * `extra` is merged into the user document in the same transaction --
 * subscription detail, `trialUsedAt`, `lastEventCreated` and so on.
 *
 * A deleted account is left deleted: no document and no Auth user means this
 * is late news about an account that is gone, and nothing is written.
 */
export async function setGrant(
  uid: string,
  source: GrantSource,
  grant: Grant,
  extra: Record<string, unknown> = {},
  keyed = false
): Promise<Entitlement> {
  const key = grantKey(source, keyed ? grant.ref : null);
  const now = Math.floor(Date.now() / 1000);
  const ref = getFirestore().doc(`users/${uid}`);

  const ent = await getFirestore().runTransaction(async (tx) => {
    const snap = await tx.get(ref);
    if (!snap.exists && !(await accountExists(uid))) return null;
    const data = snap.data() ?? {};
    const grants = withLegacyGrant(data.grants, data.entitlement);
    grants[key] = { ...grant, updatedAt: now };
    const pruned = pruneGrants(grants, now);
    const { entitlement, plan } = deriveEntitlement(pruned, now);

    // update(), not set({merge}): merge deep-merges maps, so a pruned grant
    // would survive. update() replaces each named top-level field whole.
    const payload = {
      ...extra,
      grants: pruned,
      entitlement,
      entitlementPlan: plan,
      updatedAt: now,
      pendingClaim: true,
    };
    if (snap.exists) tx.update(ref, payload);
    else tx.set(ref, payload);
    return entitlement;
  });

  if (!ent) {
    logger.info("no such account; entitlement update ignored", { uid });
    return { active: false, until: 0, source: "stripe" };
  }
  await mintClaim(uid);
  return ent;
}

/** Re-derive without changing any grant: used when a grant may simply have
 *  expired, and to heal a document whose claim was never minted. */
export async function recomputeEntitlement(uid: string): Promise<Entitlement> {
  const now = Math.floor(Date.now() / 1000);
  const ref = getFirestore().doc(`users/${uid}`);
  const ent = await getFirestore().runTransaction(async (tx) => {
    const snap = await tx.get(ref);
    if (!snap.exists && !(await accountExists(uid))) return null;
    const data = snap.data() ?? {};
    const grants = pruneGrants(withLegacyGrant(data.grants, data.entitlement), now);
    const { entitlement, plan } = deriveEntitlement(grants, now);
    const payload = { grants, entitlement, entitlementPlan: plan, updatedAt: now, pendingClaim: true };
    if (snap.exists) tx.update(ref, payload);
    else tx.set(ref, payload);
    return entitlement;
  });
  if (!ent) {
    logger.info("no such account; entitlement update ignored", { uid });
    return { active: false, until: 0, source: "stripe" };
  }
  await mintClaim(uid);
  return ent;
}

/**
 * Mint the claim from whatever the document says NOW.
 *
 * Re-reading rather than taking the entitlement as an argument is what makes
 * two concurrent setGrant calls safe: whichever mints last mints the latest
 * state, never a stale one. `pendingClaim` is cleared only after the claim is
 * set, so a failure here is healed by the next getEntitlement call.
 *
 * Claims are serialised into every ID token with a 1000-byte cap, hence the
 * terse `{ent, entExp, pl}` shape the desktop app already parses. Clients see
 * a new claim only after they refresh their token.
 */
export async function mintClaim(uid: string): Promise<void> {
  const ref = getFirestore().doc(`users/${uid}`);
  const data = (await ref.get()).data() ?? {};
  const ent: Entitlement | undefined = data.entitlement;
  const plan: "a" | "m" | null = data.entitlementPlan ?? null;

  let user;
  try {
    user = await getAuth().getUser(uid);
  } catch (err) {
    logger.warn("mintClaim: no auth user", { uid, err: String(err) });
    // Deleted between the write and the mint: the write brought the document
    // back, so take it away again. Only on user-not-found, never on an outage.
    if (isUserNotFound(err)) await ref.delete();
    return;
  }
  // Preserve claims we don't own: setCustomUserClaims replaces the object.
  const existing = { ...(user.customClaims ?? {}) };
  delete existing.ent;
  delete existing.entExp;
  delete existing.pl;

  await getAuth().setCustomUserClaims(
    uid,
    ent?.active
      ? { ...existing, ent: 1, entExp: ent.until, ...(plan ? { pl: plan } : {}) }
      : existing
  );
  await ref.set({ pendingClaim: false }, { merge: true });
}

/** Whether a user document is entitled right now, by the same rule the
 *  claim encodes. For server-side checks such as the free-match quota. */
export function isEntitled(data: Record<string, any> | undefined, now: number): boolean {
  const e = data?.entitlement;
  return !!e?.active && typeof e.until === "number" && e.until > now;
}
