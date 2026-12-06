// Unit tests for the pure entitlement, quota and gift-code logic.
// Run: npm test   (builds, then node --test)
const test = require("node:test");
const assert = require("node:assert/strict");
const g = require("../lib/grants");
const c = require("../lib/giftCode");

const NOW = 1_800_000_000;
const DAY = 86400;

test("stripe cancelled while apple active stays entitled", () => {
  const grants = {
    "stripe:sub_1": { active: false, until: 0 },
    "apple:1000": { active: true, until: NOW + 20 * DAY, plan: "a" },
  };
  const { entitlement, plan } = g.deriveEntitlement(grants, NOW);
  assert.equal(entitlement.active, true);
  assert.equal(entitlement.source, "apple");
  assert.equal(plan, "a");
});

test("latest-ending grant wins; expired grants do not count", () => {
  const grants = {
    stripe: { active: true, until: NOW - 1 },
    gift: { active: true, until: NOW + 90 * DAY },
    "google:abc": { active: true, until: NOW + 30 * DAY, plan: "m" },
  };
  const { entitlement } = g.deriveEntitlement(grants, NOW);
  assert.equal(entitlement.source, "gift");
  assert.equal(entitlement.until, NOW + 90 * DAY);
});

test("tie on until prefers a paid source over a gift", () => {
  const grants = {
    gift: { active: true, until: NOW + DAY },
    "apple:1": { active: true, until: NOW + DAY },
  };
  assert.equal(g.deriveEntitlement(grants, NOW).entitlement.source, "apple");
});

test("superseded play token's revocation does not revoke the new token", () => {
  const grants = {
    "google:old": { active: false, until: 0 },
    "google:new": { active: true, until: NOW + 30 * DAY },
  };
  assert.equal(g.deriveEntitlement(grants, NOW).entitlement.active, true);
});

test("nothing active reports inactive with the most recent source", () => {
  const grants = { "apple:1": { active: false, until: NOW - 5 * DAY }, stripe: { active: false, until: NOW - 50 * DAY } };
  const { entitlement } = g.deriveEntitlement(grants, NOW);
  assert.equal(entitlement.active, false);
  assert.equal(entitlement.source, "apple");
});

test("legacy entitlement is seeded as its own grant only when no grants exist", () => {
  const legacy = { active: true, until: NOW + DAY, source: "grandfathered" };
  assert.deepEqual(Object.keys(g.withLegacyGrant(undefined, legacy)), ["grandfathered"]);
  assert.deepEqual(Object.keys(g.withLegacyGrant({ stripe: { active: false, until: 0 } }, legacy)), ["stripe"]);
});

test("prune keeps live and recently dead grants, drops old dead ones", () => {
  const out = g.pruneGrants({
    a: { active: false, until: NOW - 200 * DAY },
    b: { active: false, until: NOW - 10 * DAY },
    c: { active: true, until: NOW + DAY },
  }, NOW);
  assert.deepEqual(Object.keys(out).sort(), ["b", "c"]);
});

test("quota: entitled is unlimited and records nothing", () => {
  assert.deepEqual(g.decideQuota(true, null, "m1", NOW, 60), { ok: true, unlimited: true });
});

test("quota: first free match is recorded", () => {
  const d = g.decideQuota(false, null, "m1", NOW, 60);
  assert.equal(d.ok, true);
  assert.equal(d.record, true);
  assert.equal(d.nextFreeAt, NOW + 60 * DAY);
});

test("quota: day 59 refused, day 60 allowed", () => {
  const last = { lastAt: NOW, matchId: "m1", platform: "ios" };
  const d59 = g.decideQuota(false, last, "m2", NOW + 59 * DAY, 60);
  assert.equal(d59.ok, false);
  assert.equal(d59.nextFreeAt, NOW + 60 * DAY);
  assert.equal(g.decideQuota(false, last, "m2", NOW + 60 * DAY, 60).ok, true);
});

test("quota: the same matchId retried is allowed without recording", () => {
  const last = { lastAt: NOW, matchId: "m1", platform: "ios" };
  const d = g.decideQuota(false, last, "m1", NOW + DAY, 60);
  assert.equal(d.ok, true);
  assert.equal(d.record, false);
});

test("freeMatchStatus mirrors the quota", () => {
  const last = { lastAt: NOW, matchId: "m1", platform: "ios" };
  assert.deepEqual(g.freeMatchStatus(false, last, NOW + DAY, 60), { available: false, nextFreeAt: NOW + 60 * DAY });
  assert.deepEqual(g.freeMatchStatus(false, last, NOW + 61 * DAY, 60), { available: true, nextFreeAt: null });
  assert.deepEqual(g.freeMatchStatus(false, null, NOW, 60), { available: true, nextFreeAt: null });
});

test("addMonths clamps to the end of a shorter month", () => {
  const nov30 = Date.UTC(2026, 10, 30) / 1000;
  assert.equal(new Date(g.addMonths(nov30, 3) * 1000).toISOString().slice(0, 10), "2027-02-28");
  const jan15 = Date.UTC(2027, 0, 15) / 1000;
  assert.equal(new Date(g.addMonths(jan15, 12) * 1000).toISOString().slice(0, 10), "2028-01-15");
});

test("maskEmail", () => {
  assert.equal(g.maskEmail("jane@gmail.com"), "j…@gmail.com");
  assert.equal(g.maskEmail(null), null);
});

test("gift codes: format, normalisation of typos, hashing", () => {
  const code = c.newGiftCode();
  assert.match(code, /^ANYA-[0-9A-HJKMNP-TV-Z]{4}-[0-9A-HJKMNP-TV-Z]{4}-[0-9A-HJKMNP-TV-Z]{4}$/);
  const canon = c.normaliseGiftCode(code);
  assert.equal(c.displayGiftCode(canon), code);
  // Look-alikes typed by hand: O→0, I and L→1, any case, spaces or dashes.
  assert.equal(c.normaliseGiftCode(" anya 0o1i-l234 5678 "), "001112345678");
  assert.equal(c.normaliseGiftCode("ANYA-ABCD-EFGH-JKMU"), null, "U is not in the alphabet");
  assert.equal(c.normaliseGiftCode("too short"), null);
  assert.equal(c.giftCodeId(canon), c.giftCodeId(c.normaliseGiftCode(code.toLowerCase())));
  assert.notEqual(c.giftCodeId("000000000000"), c.giftCodeId("000000000001"));
});
