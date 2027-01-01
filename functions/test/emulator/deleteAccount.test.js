// Account deletion against the Firestore and Auth emulators.
// Run: npm run test:emulator   (needs a Java runtime; see scripts/emulator.sh)
//
// The real functions run in this process; only Stripe's network calls are
// replaced. The webhook events are signed exactly as Stripe signs them.
const test = require("node:test");
const assert = require("node:assert/strict");

assert.ok(process.env.FIRESTORE_EMULATOR_HOST && process.env.FIREBASE_AUTH_EMULATOR_HOST,
  "refusing to run outside the emulator");
process.env.STRIPE_SECRET_KEY = "sk_test_not_real";
process.env.STRIPE_WEBHOOK_SECRET = "whsec_test";

const Stripe = require("stripe");
const fns = require("../../lib/index");
const stripeClient = require("../../lib/stripeClient");
const { emailHash } = require("../../lib/grandfather");
const { getAuth } = require("firebase-admin/auth");
const { getFirestore } = require("firebase-admin/firestore");

const db = getFirestore();
const NOW = Math.floor(Date.now() / 1000);
let n = 0;

async function account(data = {}) {
  const uid = `user${++n}_${NOW}`;
  const email = `${uid}@example.com`;
  await getAuth().createUser({ uid, email });
  await db.doc(`users/${uid}`).set({ email, refundUsed: false, ...data });
  return { uid, email, auth: { uid, token: { email } } };
}
const subscribed = (uid) => ({
  subscription: { id: `sub_${uid}`, status: "active" },
  grants: { [`stripe:sub_${uid}`]: { active: true, until: NOW + 9e5, plan: "a", ref: `sub_${uid}` } },
});
const exists = async (path) => (await db.doc(path).get()).exists;
const signedIn = (uid) => getAuth().getUser(uid).then(() => true, (e) => {
  assert.equal(e.code, "auth/user-not-found");
  return false;
});

/** Deliver a signed Stripe event to the real webhook handler. */
async function deliver(type, object) {
  const payload = JSON.stringify({ id: `evt_${++n}_${NOW}`, object: "event", type, created: NOW, data: { object } });
  const signature = Stripe.webhooks.generateTestHeaderString({ payload, secret: "whsec_test" });
  let status;
  await new Promise((resolve, reject) => {
    const res = {
      status(code) { status = code; return this; },
      send() { resolve(); return this; },
      on() { return this; }, setHeader() {}, getHeader() {},
    };
    Promise.resolve(fns.stripeWebhook(
      { method: "POST", headers: { "stripe-signature": signature }, rawBody: Buffer.from(payload) }, res)).catch(reject);
  });
  return status;
}
const cancelled = (uid) => ({
  id: `sub_${uid}`, object: "subscription", status: "canceled", metadata: { uid }, customer: "cus_x",
  items: { data: [{ price: { id: "p" }, current_period_end: NOW }] }, cancel_at_period_end: false,
});

test("deleting removes the sign-in and the user record", async () => {
  const a = await account();
  assert.deepEqual(await fns.deleteAccount.run({ auth: a.auth }), { ok: true, storeSubscription: null });
  assert.equal(await exists(`users/${a.uid}`), false);
  assert.equal(await signedIn(a.uid), false);
});

test("Stripe's cancellation does not bring the record back, during or after", async () => {
  const a = await account();
  await db.doc(`users/${a.uid}`).set(subscribed(a.uid), { merge: true });
  const real = stripeClient.cancelSubscription;
  let during;
  stripeClient.cancelSubscription = async (id) => {
    assert.equal(id, `sub_${a.uid}`);
    during = deliver("customer.subscription.deleted", cancelled(a.uid));   // races the deletion
  };
  try { await fns.deleteAccount.run({ auth: a.auth }); } finally { stripeClient.cancelSubscription = real; }
  assert.equal(await during, 200);
  assert.equal(await exists(`users/${a.uid}`), false);

  assert.equal(await deliver("customer.subscription.deleted", cancelled(a.uid)), 200);
  assert.equal(await exists(`users/${a.uid}`), false);
});

test("a failed Stripe cancellation deletes nothing", async () => {
  const a = await account();
  await db.doc(`users/${a.uid}`).set(subscribed(a.uid), { merge: true });
  const real = stripeClient.cancelSubscription;
  stripeClient.cancelSubscription = async () => { throw new Error("stripe is down"); };
  try { await assert.rejects(fns.deleteAccount.run({ auth: a.auth })); } finally { stripeClient.cancelSubscription = real; }
  assert.equal(await exists(`users/${a.uid}`), true);
  assert.equal(await signedIn(a.uid), true);
});

test("another device's leftover token cannot recreate the record", async () => {
  const a = await account();
  await fns.deleteAccount.run({ auth: a.auth });
  for (const call of [
    fns.getEntitlement.run({ auth: a.auth, data: {} }),
    fns.claimMatch.run({ auth: a.auth, data: { matchId: "match-12345678", platform: "ios" } }),
  ]) await assert.rejects(call, { code: "unauthenticated" });
  assert.equal(await exists(`users/${a.uid}`), false);
});

test("deleting twice is harmless and keeps what was used", async () => {
  const a = await account({ trialUsedAt: 123, refundUsed: true });
  await fns.deleteAccount.run({ auth: a.auth });
  assert.equal((await fns.deleteAccount.run({ auth: a.auth })).ok, true);
  const kept = (await db.doc(`deletedAccounts/${emailHash(a.email)}`).get()).data();
  assert.equal(kept.trialUsedAt, 123);
  assert.equal(kept.refundUsed, true);
  assert.ok(!JSON.stringify(kept).includes(a.email));
});

test("signing up again with the same email carries the used trial over", async () => {
  const a = await account({ trialUsedAt: 456 });
  await fns.deleteAccount.run({ auth: a.auth });
  await fns.onUserCreated.run({ data: { uid: `${a.uid}_again`, email: a.email } });
  assert.equal((await db.doc(`users/${a.uid}_again`).get()).data().trialUsedAt, 456);
});

test("a store subscription is reported so the app can say to cancel it", async () => {
  const a = await account({ grants: { "google:x": { active: true, until: NOW + 9e5 } } });
  assert.equal((await fns.deleteAccount.run({ auth: a.auth })).storeSubscription, "google");
});

test("a live account whose document is missing still gets its grant", async () => {
  const a = await account();
  await db.doc(`users/${a.uid}`).delete();
  const { setGrant } = require("../../lib/entitlement");
  const ent = await setGrant(a.uid, "gift", { active: true, until: NOW + 9e5, plan: null, ref: null });
  assert.equal(ent.active, true);
  assert.equal((await getAuth().getUser(a.uid)).customClaims.ent, 1);
});
