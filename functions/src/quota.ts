/**
 * The free tier: one match every FREE_MATCH_PERIOD_DAYS for a signed-in
 * account without Premium, counted here so it is the same allowance on the
 * iPhone, Android and the desktop.
 *
 * The apps call claimMatch once, when the user asks for a reel -- never while
 * recording (a match cannot be recorded again) and never inside a render.
 * What reaches the server is a random match id and a platform tag: no video,
 * no results, nothing about the tennis.
 */
import { getFirestore } from "firebase-admin/firestore";
import { HttpsError, onCall } from "firebase-functions/v2/https";
import { logger } from "firebase-functions";

import { FREE_MATCH_PERIOD_DAYS, REGION } from "./config";
import { isEntitled } from "./entitlement";
import { decideQuota } from "./grants";
import { requireLiveUid } from "./callables";

const PLATFORMS = new Set(["ios", "android", "desktop"]);

export const claimMatch = onCall({ region: REGION }, async (request) => {
  const uid = await requireLiveUid(request.auth);
  const matchId = String(request.data?.matchId ?? "");
  const platform = String(request.data?.platform ?? "");

  if (!/^[A-Za-z0-9_-]{8,64}$/.test(matchId)) {
    throw new HttpsError("invalid-argument", "matchId must be 8-64 url-safe characters.");
  }
  if (!PLATFORMS.has(platform)) {
    throw new HttpsError("invalid-argument", "platform must be ios, android or desktop.");
  }

  // A password account must have verified its address before it gets a free
  // match: otherwise the free tier is unlimited for anyone with a stock of
  // made-up addresses. Apple and Google sign-ins arrive verified.
  const token = request.auth!.token;
  if (token.firebase?.sign_in_provider === "password" && !token.email_verified) {
    throw new HttpsError(
      "failed-precondition",
      "Please verify your email address first -- check your inbox for the link.",
      { reason: "email_unverified" }
    );
  }

  const ref = getFirestore().doc(`users/${uid}`);
  const now = Math.floor(Date.now() / 1000);

  const decision = await getFirestore().runTransaction(async (tx) => {
    const data = (await tx.get(ref)).data() ?? {};
    const d = decideQuota(isEntitled(data, now), data.freeMatch, matchId, now, FREE_MATCH_PERIOD_DAYS);
    if (d.ok && "record" in d && d.record) {
      tx.set(ref, { freeMatch: { lastAt: now, matchId, platform } }, { merge: true });
    }
    return d;
  });

  if (!decision.ok) {
    logger.info("free match refused", { uid, platform, nextFreeAt: decision.nextFreeAt });
    return { ok: false, nextFreeAt: decision.nextFreeAt };
  }
  if ("unlimited" in decision) return { ok: true, unlimited: true };

  if (decision.record) logger.info("free match claimed", { uid, platform });
  return { ok: true, free: true, nextFreeAt: decision.nextFreeAt };
});
