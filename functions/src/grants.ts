/**
 * Pure entitlement and quota arithmetic. No Firebase, no Stripe, no clock of
 * its own -- every function takes `now` -- so all of it is unit-tested in
 * test/grants.test.js without an emulator.
 *
 * The model: an account may be paid for from several places at once (Stripe on
 * the desktop, the App Store, Google Play, a gift code, a comp). Each source
 * writes only its OWN grant under `users/{uid}.grants`, and the account's
 * entitlement is derived from all of them here. Before this existed, every
 * source wrote `entitlement` directly, so a Stripe cancellation would have
 * revoked a live App Store subscription on the same account.
 */

export type GrantSource =
  | "stripe" | "apple" | "google" | "gift" | "grandfathered" | "comp";

export const SOURCES: readonly GrantSource[] =
  ["stripe", "apple", "google", "gift", "grandfathered", "comp"];

export interface Grant {
  active: boolean;
  /** Unix seconds. */
  until: number;
  /** Plan letter for the claim, "a" (annual) or "m" (monthly); null for
   *  grants that are not a subscription (gift, comp, grandfathered). */
  plan?: "a" | "m" | null;
  /** The source's own id: Stripe subscription id, Apple
   *  originalTransactionId, hashed Play purchase token, gift code hash. */
  ref?: string | null;
  updatedAt?: number;
}

export interface Entitlement {
  active: boolean;
  until: number;
  source: GrantSource;
}

/**
 * Grants are keyed `source` or `source:ref`. A ref in the key is what lets one
 * account hold two Play tokens (an upgrade supersedes the old one, but the old
 * one's EXPIRED notification can still arrive afterwards) without the stale
 * token's revocation overwriting the live one.
 */
export function grantKey(source: GrantSource, ref?: string | null): string {
  return ref ? `${source}:${ref}` : source;
}

export function sourceOfKey(key: string): GrantSource | null {
  const s = key.split(":", 1)[0] as GrantSource;
  return SOURCES.includes(s) ? s : null;
}

/**
 * Documents written before grants existed carry only `entitlement`. Treat
 * that as a grant from its own source so the first recompute does not drop a
 * grandfathered tester or a comp.
 */
export function withLegacyGrant(
  grants: Record<string, Grant> | undefined,
  legacy: Entitlement | undefined
): Record<string, Grant> {
  const out = { ...(grants ?? {}) };
  if (Object.keys(out).length === 0 && legacy?.active && sourceOfKey(legacy.source)) {
    out[legacy.source] = { active: true, until: legacy.until, plan: null };
  }
  return out;
}

/**
 * The account's entitlement: live if any grant is active and unexpired, until
 * the latest such grant ends. The winning grant names the source -- that is
 * what the clients use to say "billed through the App Store".
 *
 * Ties on `until` go to the paid store sources first, so a gift that happens
 * to end on the same second as a subscription does not hide where the
 * subscription is managed.
 */
export function deriveEntitlement(
  grants: Record<string, Grant>,
  now: number
): { entitlement: Entitlement; plan: "a" | "m" | null } {
  const rank: Record<GrantSource, number> =
    { stripe: 0, apple: 0, google: 0, gift: 1, comp: 2, grandfathered: 3 };
  let best: { key: string; g: Grant } | null = null;

  for (const [key, g] of Object.entries(grants)) {
    const src = sourceOfKey(key);
    if (!src || !g?.active || !(g.until > now)) continue;
    if (
      !best ||
      g.until > best.g.until ||
      (g.until === best.g.until && rank[src] < rank[sourceOfKey(best.key)!])
    ) {
      best = { key, g };
    }
  }

  if (!best) {
    // Report the most recent source we know of, so the account screen can
    // still say where a lapsed subscription lived. (Firestore does not keep
    // map order, so "most recent" means latest `until`, not last key.)
    let last: GrantSource | null = null;
    let lastUntil = -1;
    for (const [key, g] of Object.entries(grants)) {
      const src = sourceOfKey(key);
      if (src && (g?.until ?? 0) > lastUntil) { last = src; lastUntil = g.until ?? 0; }
    }
    return { entitlement: { active: false, until: 0, source: last ?? "stripe" }, plan: null };
  }

  return {
    entitlement: { active: true, until: best.g.until, source: sourceOfKey(best.key)! },
    plan: best.g.plan ?? null,
  };
}

/** Drop grants that have been dead for a long time, so the map stays small.
 *  Dead-but-recent ones are kept: they are what "your App Store subscription
 *  expired on…" is read from. */
export function pruneGrants(
  grants: Record<string, Grant>,
  now: number,
  keepDays = 90
): Record<string, Grant> {
  const cutoff = now - keepDays * 86400;
  const out: Record<string, Grant> = {};
  for (const [k, g] of Object.entries(grants)) {
    if (g.active || g.until > cutoff) out[k] = g;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Free-match quota
// ---------------------------------------------------------------------------

export interface FreeMatch {
  lastAt: number;
  matchId: string;
  platform: string;
}

export type QuotaDecision =
  | { ok: true; unlimited: true }
  | { ok: true; free: true; nextFreeAt: number; record: boolean }
  | { ok: false; nextFreeAt: number };

/**
 * May this account make a reel from `matchId` now?
 *
 * Rolling window, not calendar: the next free match is exactly `periodDays`
 * after the last one started, so there is no "use one Dec 31, another Jan 1".
 * The same matchId asking again is always allowed and records nothing, which
 * makes a retry after a dropped response safe.
 */
export function decideQuota(
  entitled: boolean,
  last: FreeMatch | null | undefined,
  matchId: string,
  now: number,
  periodDays: number
): QuotaDecision {
  if (entitled) return { ok: true, unlimited: true };
  const period = periodDays * 86400;

  if (last && last.matchId === matchId) {
    return { ok: true, free: true, nextFreeAt: last.lastAt + period, record: false };
  }
  if (last && now - last.lastAt < period) {
    return { ok: false, nextFreeAt: last.lastAt + period };
  }
  return { ok: true, free: true, nextFreeAt: now + period, record: true };
}

/** What getEntitlement reports for the home-screen line. */
export function freeMatchStatus(
  entitled: boolean,
  last: FreeMatch | null | undefined,
  now: number,
  periodDays: number
): { available: boolean; nextFreeAt: number | null } {
  if (entitled) return { available: true, nextFreeAt: null };
  if (!last) return { available: true, nextFreeAt: null };
  const next = last.lastAt + periodDays * 86400;
  return next <= now ? { available: true, nextFreeAt: null } : { available: false, nextFreeAt: next };
}

// ---------------------------------------------------------------------------
// Dates
// ---------------------------------------------------------------------------

/** `from` plus whole calendar months, in UTC. A 3-month gift redeemed on
 *  Nov 30 ends Feb 28 (or 29), not Mar 2: JS Date overflow is clamped. */
export function addMonths(from: number, months: number): number {
  const d = new Date(from * 1000);
  const day = d.getUTCDate();
  d.setUTCDate(1);
  d.setUTCMonth(d.getUTCMonth() + months);
  const lastDay = new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 1, 0)).getUTCDate();
  d.setUTCDate(Math.min(day, lastDay));
  return Math.floor(d.getTime() / 1000);
}

/** "j…@gmail.com" -- enough for someone to recognise their own other account,
 *  not enough to disclose a stranger's address. */
export function maskEmail(email: string | null | undefined): string | null {
  if (!email || !email.includes("@")) return null;
  const [user, domain] = email.split("@");
  return `${user.slice(0, 1)}…@${domain}`;
}
