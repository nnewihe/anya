/**
 * Gift codes: bought on the website, redeemed on the website (or the desktop
 * app), and then simply part of the account on every platform.
 *
 * Why the web and not the apps: App Store guideline 3.1.1 allows digital gift
 * cards to be sold in an iOS app only through in-app purchase, and forbids
 * unlocking features with codes inside the app. Premium bought or redeemed on
 * the web reaching the app is the "multiplatform service" case 3.1.3(b)
 * permits. So neither phone app mentions gifts at all.
 *
 * Flow:
 *   gift.html → createGiftCheckout (Stripe Checkout, one-time payment)
 *   → stripeWebhook checkout.session.completed → fulfilGiftOrder: mint a
 *     code, email the buyer a receipt and a printable PDF card, and email the
 *     recipient now or on their delivery date (sendScheduledGifts)
 *   → redeem.html → redeemGiftCode → a `gift` grant on the account.
 *
 * Physical cards for clubs are minted in inactive batches by
 * scripts/mint_gift_batch.js and activated when the club pays.
 *
 * Email goes through the Firebase "Trigger Email" extension: writing a
 * document to `mail/` sends it. See functions/GIFTS.md for its setup.
 */
import { FieldValue, getFirestore } from "firebase-admin/firestore";
import { HttpsError, onCall, onRequest } from "firebase-functions/v2/https";
import { onSchedule } from "firebase-functions/v2/scheduler";
import { logger } from "firebase-functions";
import type Stripe from "stripe";
import { PDFDocument, rgb, StandardFonts } from "pdf-lib";
import * as QRCode from "qrcode";

import {
  GIFT_ALLOWED_ORIGINS, PRICE_GIFT_12, PRICE_GIFT_3, REGION, SITE_URL, STRIPE_SECRET_KEY,
} from "./config";
import { setGrant } from "./entitlement";
import { addMonths } from "./grants";
import { displayGiftCode, giftCodeId, newGiftCode, normaliseGiftCode } from "./giftCode";
import { requireLiveUid, userDoc } from "./callables";
import { stripe } from "./stripeClient";

const MONTHS = new Set([3, 12]);

/** The public site, never empty: a printed card with a broken address can't
 *  be reprinted. (Params read as "" outside the Functions runtime.) */
function site(): string {
  return (SITE_URL.value() || "https://nnewihe.github.io/anya").replace(/\/$/, "");
}

function clip(v: unknown, max: number): string {
  return String(v ?? "").trim().slice(0, max);
}

function escapeHtml(s: string): string {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]!));
}

/** "2026-12-25" → 14:00 UTC that day (morning across the US, afternoon in
 *  Europe). Null for no date or a date in the past (= send now). */
export function parseDeliverAt(s: string, now: number): number | null {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(s)) return null;
  const t = Math.floor(Date.parse(`${s}T14:00:00Z`) / 1000);
  if (!Number.isFinite(t) || t <= now) return null;
  if (t > now + 366 * 86400) throw new HttpsError("invalid-argument", "Delivery date is too far ahead.");
  return t;
}

// ---------------------------------------------------------------------------
// Buy
// ---------------------------------------------------------------------------

/** Plain HTTP (not a callable): the buyer needs no Anya account. */
export const createGiftCheckout = onRequest(
  { region: REGION, secrets: [STRIPE_SECRET_KEY], cors: GIFT_ALLOWED_ORIGINS },
  async (req, res) => {
    if (req.method !== "POST") {
      res.status(405).json({ error: "POST only" });
      return;
    }
    const b = req.body ?? {};
    const months = Number(b.months);
    if (!MONTHS.has(months)) {
      res.status(400).json({ error: "months must be 3 or 12" });
      return;
    }
    const price = months === 3 ? PRICE_GIFT_3.value() : PRICE_GIFT_12.value();
    if (!price) {
      res.status(503).json({ error: "Gifts aren't on sale yet." });
      return;
    }

    const recipientEmail = clip(b.recipientEmail, 200);
    if (recipientEmail && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(recipientEmail)) {
      res.status(400).json({ error: "That recipient email doesn't look right." });
      return;
    }
    const now = Math.floor(Date.now() / 1000);
    let deliverAt: number | null;
    try {
      deliverAt = parseDeliverAt(clip(b.deliverAt, 10), now);
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
      return;
    }

    // Stripe metadata values are capped at 500 characters.
    const metadata = {
      kind: "gift",
      months: String(months),
      recipientName: clip(b.recipientName, 80),
      recipientEmail,
      fromName: clip(b.fromName, 80),
      message: clip(b.message, 400),
      deliverAt: deliverAt ? String(deliverAt) : "",
    };

    const session = await stripe().checkout.sessions.create({
      mode: "payment",
      line_items: [{ price, quantity: 1 }],
      metadata,
      // Copied onto the charge so a refund can find (and void) the code.
      payment_intent_data: { metadata: { kind: "gift" } },
      automatic_tax: { enabled: true },
      billing_address_collection: "auto",
      allow_promotion_codes: true,
      success_url: `${site()}/gift.html?status=success&session_id={CHECKOUT_SESSION_ID}`,
      cancel_url: `${site()}/gift.html?status=cancelled`,
    });

    logger.info("gift checkout created", { months, scheduled: !!deliverAt });
    res.status(200).json({ url: session.url });
  }
);

// ---------------------------------------------------------------------------
// Fulfil (called from the Stripe webhook)
// ---------------------------------------------------------------------------

export async function fulfilGiftOrder(session: Stripe.Checkout.Session): Promise<void> {
  const db = getFirestore();
  const orderRef = db.doc(`giftOrders/${session.id}`);
  const m = session.metadata ?? {};
  const months = Number(m.months);
  if (!MONTHS.has(months)) {
    logger.error("gift order with bad months", { session: session.id, months: m.months });
    return;
  }
  if (session.payment_status !== "paid") {
    // Delayed payment methods complete later via async_payment_succeeded;
    // card checkouts are always paid here.
    logger.warn("gift checkout completed unpaid", { session: session.id });
    return;
  }

  const canonical = normaliseGiftCode(newGiftCode())!;
  const code = displayGiftCode(canonical);
  const now = Math.floor(Date.now() / 1000);
  const buyerEmail = session.customer_details?.email ?? null;
  const deliverAt = m.deliverAt ? Number(m.deliverAt) : null;
  const recipientEmail = m.recipientEmail || null;

  // Idempotent on the Checkout Session: a replayed webhook finds the order.
  try {
    await db.runTransaction(async (tx) => {
      if ((await tx.get(orderRef)).exists) throw Object.assign(new Error("dup"), { dup: true });
      tx.create(orderRef, {
        code, months, buyerEmail, recipientEmail,
        recipientName: m.recipientName || null,
        fromName: m.fromName || null,
        message: m.message || null,
        deliverAt, recipientDelivered: !recipientEmail,
        paymentIntent: session.payment_intent ?? null,
        amountTotal: session.amount_total ?? null,
        currency: session.currency ?? null,
        createdAt: now,
      });
      tx.create(db.doc(`giftCodes/${giftCodeId(canonical)}`), {
        months, status: "active", orderId: session.id, batch: null, createdAt: now,
      });
    });
  } catch (err) {
    if ((err as { dup?: boolean }).dup) {
      logger.info("gift order already fulfilled", { session: session.id });
      return;
    }
    throw err;
  }

  const pdf = await giftCardPdf({
    code, months,
    to: m.recipientName || "", from: m.fromName || "", message: m.message || "",
  });

  if (buyerEmail) {
    const when = recipientEmail
      ? deliverAt
        ? `We'll email it to ${escapeHtml(recipientEmail)} on ${new Date(deliverAt * 1000).toDateString()}.`
        : `We've also emailed it to ${escapeHtml(recipientEmail)}.`
      : "Print the attached card, or pass the code on however you like.";
    await queueMail(buyerEmail, `Your Anya Premium gift: ${code}`, `
      <p>Thank you! Here is your gift of <b>${months} months of Anya Premium</b>.</p>
      <p style="font-size:20px;font-family:monospace"><b>${code}</b></p>
      <p>${when}</p>
      <p>To redeem: <a href="${redeemUrl(code)}">${escapeHtml(site())}/redeem.html</a>,
      sign in or create an account, and the Premium time is added to that account on
      iPhone, Android and the desktop app.</p>
      <p>The code doesn't expire. Keep this email until it has been redeemed.</p>`,
    pdf);
  }

  if (recipientEmail && !deliverAt) {
    await sendToRecipient(orderRef.id);
  }
  logger.info("gift order fulfilled", { session: session.id, months, scheduled: !!deliverAt });
}

/** A refunded gift purchase: void the code if it is still unredeemed.
 *  Returns true if the charge was a gift (handled), false otherwise. */
export async function voidGiftForPayment(paymentIntent: string | null): Promise<boolean> {
  if (!paymentIntent) return false;
  const db = getFirestore();
  const q = await db.collection("giftOrders").where("paymentIntent", "==", paymentIntent).limit(1).get();
  if (q.empty) return false;
  const order = q.docs[0].data();
  const codeRef = db.doc(`giftCodes/${giftCodeId(normaliseGiftCode(order.code)!)}`);
  const voided = await db.runTransaction(async (tx) => {
    const c = await tx.get(codeRef);
    if (c.data()?.status !== "active") return false;
    tx.update(codeRef, { status: "void", voidedAt: Math.floor(Date.now() / 1000) });
    return true;
  });
  if (voided) logger.info("refunded gift code voided", { order: q.docs[0].id });
  else logger.warn("refunded gift was already redeemed -- review by hand", { order: q.docs[0].id });
  return true;
}

// ---------------------------------------------------------------------------
// Deliver
// ---------------------------------------------------------------------------

function redeemUrl(code: string): string {
  // Fragment, not query: the code never reaches a server log.
  return `${site()}/redeem.html#code=${encodeURIComponent(code)}`;
}

async function queueMail(to: string, subject: string, html: string, pdf?: Uint8Array): Promise<void> {
  await getFirestore().collection("mail").add({
    to,
    message: {
      subject,
      html,
      ...(pdf ? {
        attachments: [{
          filename: "anya-premium-gift.pdf",
          content: Buffer.from(pdf).toString("base64"),
          encoding: "base64",
        }],
      } : {}),
    },
  });
}

async function sendToRecipient(orderId: string): Promise<void> {
  const ref = getFirestore().doc(`giftOrders/${orderId}`);
  const o = (await ref.get()).data();
  if (!o || o.recipientDelivered || !o.recipientEmail) return;

  const pdf = await giftCardPdf({
    code: o.code, months: o.months, to: o.recipientName ?? "", from: o.fromName ?? "", message: o.message ?? "",
  });
  const from = o.fromName ? escapeHtml(o.fromName) : "Someone";
  await queueMail(o.recipientEmail, `${o.fromName || "Someone"} sent you Anya Premium`, `
    <p>${from} has given you <b>${o.months} months of Anya Premium</b>: unlimited
    highlight reels of your tennis matches on iPhone, Android and the desktop.</p>
    ${o.message ? `<blockquote>${escapeHtml(o.message)}</blockquote>` : ""}
    <p style="font-size:20px;font-family:monospace"><b>${o.code}</b></p>
    <p><a href="${redeemUrl(o.code)}">Redeem your gift</a>, then sign in to the Anya app
    with the same account.</p>`,
  pdf);
  await ref.update({ recipientDelivered: true, recipientDeliveredAt: FieldValue.serverTimestamp() });
}

/** Hourly: send any gift whose delivery date has arrived. */
export const sendScheduledGifts = onSchedule(
  { schedule: "every 60 minutes", region: REGION },
  async () => {
    const now = Math.floor(Date.now() / 1000);
    const due = await getFirestore().collection("giftOrders")
      .where("recipientDelivered", "==", false)
      .where("deliverAt", "<=", now)
      .limit(200)
      .get();
    for (const d of due.docs) {
      try {
        await sendToRecipient(d.id);
      } catch (err) {
        logger.error("scheduled gift send failed", { order: d.id, err: String(err) });
      }
    }
    if (!due.empty) logger.info("scheduled gifts sent", { count: due.size });
  }
);

// ---------------------------------------------------------------------------
// Redeem
// ---------------------------------------------------------------------------

/**
 * Add a gift's months to the signed-in account.
 *
 * Gifts stack: the new time starts when the account's current Premium ends
 * (or now, if it has none), so nothing is wasted. For a Stripe subscriber we
 * also push the next charge back to the end of the gift. App Store and Play
 * subscriptions cannot be deferred by us, so we say so and suggest turning
 * auto-renew off.
 */
export const redeemGiftCode = onCall(
  { region: REGION, secrets: [STRIPE_SECRET_KEY] },
  async (request) => {
    const uid = await requireLiveUid(request.auth);
    const canonical = normaliseGiftCode(String(request.data?.code ?? ""));
    if (!canonical) {
      throw new HttpsError("invalid-argument", "That doesn't look like an Anya gift code.");
    }
    const db = getFirestore();
    const codeRef = db.doc(`giftCodes/${giftCodeId(canonical)}`);
    const userRef = db.doc(`users/${uid}`);
    const now = Math.floor(Date.now() / 1000);

    const { months, until } = await db.runTransaction(async (tx) => {
      const c = await tx.get(codeRef);
      if (!c.exists) throw new HttpsError("not-found", "We couldn't find that gift code.");
      const cd = c.data()!;
      if (cd.status === "redeemed") {
        throw new HttpsError("failed-precondition",
          cd.redeemedBy === uid ? "You've already redeemed this code." : "This code has already been redeemed.",
          { reason: "redeemed" });
      }
      if (cd.status !== "active") {
        throw new HttpsError("failed-precondition", "This code isn't active.", { reason: cd.status });
      }

      const u = (await tx.get(userRef)).data() ?? {};
      const giftUntil: number = u.grants?.gift?.active ? u.grants.gift.until : 0;
      const entUntil: number = u.entitlement?.active ? u.entitlement.until : 0;
      const start = Math.max(now, giftUntil, entUntil);
      const end = addMonths(start, cd.months);

      tx.update(codeRef, { status: "redeemed", redeemedBy: uid, redeemedAt: now });
      return { months: cd.months as number, until: end };
    });

    await setGrant(uid, "gift", { active: true, until, plan: null, ref: null });

    const user = await userDoc(uid);
    let note: "stripe_deferred" | "store_subscription" | null = null;
    const sub = user.subscription;
    if (user.entitlement?.source === "apple" || user.entitlement?.source === "google") {
      note = "store_subscription";
    } else if (sub?.id && ["active", "trialing", "past_due"].includes(sub.status) && !sub.cancelAtPeriodEnd) {
      try {
        // trial_end moves the next charge to the end of the gift. The webhook
        // then rewrites the stripe grant from the updated subscription.
        await stripe().subscriptions.update(sub.id, { trial_end: until, proration_behavior: "none" });
        note = "stripe_deferred";
      } catch (err) {
        // The gift grant already stands on its own; only the deferral failed.
        logger.error("could not defer stripe charge for a gift", { uid, err: String(err) });
      }
    }

    logger.info("gift code redeemed", { uid, months, note });
    return { months, until, note };
  }
);

// ---------------------------------------------------------------------------
// The printable card
// ---------------------------------------------------------------------------

/** The standard PDF fonts are WinAnsi only; anything else (emoji, CJK) would
 *  throw, so it is replaced rather than failing the whole order. */
function winAnsi(s: string): string {
  return s
    .replace(/[\u2018\u2019]/g, "'").replace(/[\u201C\u201D]/g, '"')
    .replace(/[\u2013\u2014]/g, "-").replace(/\u2026/g, "...")
    // Emoji and other astral symbols: drop, don't print "??".
    .replace(/[\u{10000}-\u{10FFFF}\uFE0F\u200D]/gu, "")
    .replace(/[^\x20-\x7E\xA0-\xFF]/g, "?")
    .replace(/ {2,}/g, " ");
}

function wrap(text: string, width: number, size: number, measure: (t: string, s: number) => number): string[] {
  const lines: string[] = [];
  let line = "";
  for (const word of text.split(/\s+/).filter(Boolean)) {
    const next = line ? `${line} ${word}` : word;
    if (measure(next, size) > width && line) {
      lines.push(line);
      line = word;
    } else {
      line = next;
    }
  }
  if (line) lines.push(line);
  return lines;
}

/** A6 landscape: fold-free, fits a stocking or an envelope, prints on any
 *  home printer (four to an A4/Letter sheet with "multiple pages per sheet"). */
export async function giftCardPdf(o: {
  code: string; months: number; to: string; from: string; message: string;
}): Promise<Uint8Array> {
  const doc = await PDFDocument.create();
  doc.setTitle("Anya Premium gift");
  const page = doc.addPage([420, 298]);
  const bold = await doc.embedFont(StandardFonts.HelveticaBold);
  const regular = await doc.embedFont(StandardFonts.Helvetica);
  const mono = await doc.embedFont(StandardFonts.CourierBold);
  const ink = rgb(0.07, 0.15, 0.12);
  const accent = rgb(0.80, 0.95, 0.25);

  page.drawRectangle({ x: 0, y: 0, width: 420, height: 298, color: rgb(0.05, 0.27, 0.20) });
  page.drawRectangle({ x: 12, y: 12, width: 396, height: 274, color: rgb(1, 1, 1) });
  page.drawRectangle({ x: 12, y: 238, width: 396, height: 48, color: accent });
  page.drawText("A gift of Anya Premium", { x: 26, y: 256, size: 20, font: bold, color: ink });
  page.drawText(`${o.months} months`, { x: 26, y: 214, size: 16, font: bold, color: ink });

  let y = 194;
  if (o.to) { page.drawText(winAnsi(`For ${o.to}`), { x: 26, y, size: 11, font: regular, color: ink }); y -= 15; }
  if (o.from) { page.drawText(winAnsi(`From ${o.from}`), { x: 26, y, size: 11, font: regular, color: ink }); y -= 15; }
  if (o.message) {
    const lines = wrap(winAnsi(o.message), 250, 10, (t, s) => regular.widthOfTextAtSize(t, s)).slice(0, 5);
    y -= 4;
    for (const l of lines) { page.drawText(l, { x: 26, y, size: 10, font: regular, color: ink }); y -= 13; }
  }

  page.drawText("Your code", { x: 26, y: 70, size: 9, font: regular, color: ink });
  page.drawText(o.code, { x: 26, y: 50, size: 17, font: mono, color: ink });
  page.drawText(winAnsi(`Redeem at ${site().replace(/^https?:\/\//, "")}/redeem.html`),
    { x: 26, y: 28, size: 8, font: regular, color: ink });

  const qr = await QRCode.toBuffer(redeemUrl(o.code), { margin: 1, width: 300 });
  const img = await doc.embedPng(qr);
  page.drawImage(img, { x: 298, y: 60, width: 96, height: 96 });
  page.drawText("Scan to redeem", { x: 310, y: 46, size: 8, font: regular, color: ink });

  return doc.save();
}
