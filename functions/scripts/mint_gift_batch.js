#!/usr/bin/env node
/**
 * mint_gift_batch.js -- physical gift cards (club pro shops, stocking
 * stuffers sold in person).
 *
 * Codes are minted INACTIVE: a printed card that goes missing before the club
 * has paid is worth nothing. Activate the batch when the invoice is paid; void
 * it if the cards are lost.
 *
 *   export GOOGLE_APPLICATION_CREDENTIALS=/path/to/serviceAccount.json
 *   node scripts/mint_gift_batch.js mint     HOLIDAY26-RIVERSIDE 3 200 > riverside.csv
 *   node scripts/mint_gift_batch.js activate HOLIDAY26-RIVERSIDE
 *   node scripts/mint_gift_batch.js void     HOLIDAY26-RIVERSIDE
 *   node scripts/mint_gift_batch.js status   HOLIDAY26-RIVERSIDE
 *   node scripts/mint_gift_batch.js lookup   ANYA-XXXX-XXXX-XXXX
 *
 * The CSV (code, months, redeem_url) goes to the printer for scratch-off
 * cards. It is the ONLY copy of the codes -- giftCodes/ stores hashes -- so
 * keep it in the password manager, not in the repo.
 *
 * Plain JS against the compiled lib/ (run `npm run build` first) so the code
 * format and hashing are exactly the ones redeemGiftCode uses.
 */
const { initializeApp } = require("firebase-admin/app");
const { getFirestore } = require("firebase-admin/firestore");
const { newGiftCode, normaliseGiftCode, giftCodeId } = require("../lib/giftCode");

const SITE = process.env.SITE_URL || "https://nnewihe.github.io/anya";

async function main() {
  const [cmd, batchId, ...rest] = process.argv.slice(2);
  if (!cmd || !batchId) return usage();
  initializeApp();
  const db = getFirestore();
  const now = Math.floor(Date.now() / 1000);

  if (cmd === "mint") {
    const months = Number(rest[0]);
    const count = Number(rest[1]);
    if (![3, 12].includes(months) || !(count > 0 && count <= 5000)) return usage();
    const batchRef = db.doc(`giftBatches/${batchId}`);
    if ((await batchRef.get()).exists) throw new Error(`batch ${batchId} already exists`);
    await batchRef.set({ months, count, status: "inactive", createdAt: now });

    console.log("code,months,redeem_url");
    for (let i = 0; i < count; i += 400) {
      const w = db.batch();
      for (let j = i; j < Math.min(count, i + 400); j++) {
        const code = newGiftCode();
        w.create(db.doc(`giftCodes/${giftCodeId(normaliseGiftCode(code))}`),
          { months, status: "inactive", batch: batchId, orderId: null, createdAt: now });
        console.log(`${code},${months},${SITE}/redeem.html#code=${code}`);
      }
      await w.commit();
    }
    console.error(`minted ${count} inactive ${months}-month codes in ${batchId}`);
    return;
  }

  if (cmd === "activate" || cmd === "void") {
    const from = cmd === "activate" ? "inactive" : null;
    const to = cmd === "activate" ? "active" : "void";
    const q = await db.collection("giftCodes").where("batch", "==", batchId).get();
    let n = 0;
    const docs = q.docs.filter((d) => d.data().status !== "redeemed" && (!from || d.data().status === from));
    for (let i = 0; i < docs.length; i += 400) {
      const w = db.batch();
      docs.slice(i, i + 400).forEach((d) => { w.update(d.ref, { status: to, [`${to}At`]: now }); n++; });
      await w.commit();
    }
    await db.doc(`giftBatches/${batchId}`).set({ status: to, [`${to}At`]: now }, { merge: true });
    console.log(`${cmd}: ${n} codes in ${batchId} are now ${to}`);
    return;
  }

  if (cmd === "status") {
    const q = await db.collection("giftCodes").where("batch", "==", batchId).get();
    const by = {};
    q.docs.forEach((d) => { const s = d.data().status; by[s] = (by[s] || 0) + 1; });
    console.log(batchId, by);
    return;
  }

  if (cmd === "lookup") {
    const canonical = normaliseGiftCode(batchId);
    if (!canonical) throw new Error("not a gift code");
    const d = await db.doc(`giftCodes/${giftCodeId(canonical)}`).get();
    console.log(d.exists ? d.data() : "no such code");
    return;
  }
  usage();
}

function usage() {
  console.error("mint <batch> <3|12> <count> | activate <batch> | void <batch> | status <batch> | lookup <code>");
  process.exitCode = 1;
}

main().catch((e) => { console.error(e.message || e); process.exitCode = 1; });
