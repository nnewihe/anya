/**
 * Gift code format, pure so it is unit-tested.
 *
 * ANYA-XXXX-XXXX-XXXX in Crockford base32: 12 symbols, 60 bits. That is far
 * beyond guessable at any rate a callable can be hit, and short enough to read
 * off a scratch card. Crockford because its alphabet has no I, L, O or U, and
 * normalisation maps the look-alikes people type (O→0, I/L→1) back.
 */
import { createHash, randomBytes } from "crypto";

const ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";

export function newGiftCode(): string {
  const bytes = randomBytes(12);
  let s = "";
  for (let i = 0; i < 12; i++) s += ALPHABET[bytes[i] & 31];
  return `ANYA-${s.slice(0, 4)}-${s.slice(4, 8)}-${s.slice(8, 12)}`;
}

/** Canonical form for hashing: 12 symbols, upper case, no prefix or dashes.
 *  Returns null for anything that cannot be one of our codes. */
export function normaliseGiftCode(input: string): string | null {
  let s = String(input ?? "").toUpperCase().replace(/[\s-]/g, "");
  if (s.startsWith("ANYA")) s = s.slice(4);
  s = s.replace(/O/g, "0").replace(/[IL]/g, "1");
  if (s.length !== 12) return null;
  for (const c of s) if (!ALPHABET.includes(c)) return null;
  return s;
}

export function displayGiftCode(canonical: string): string {
  return `ANYA-${canonical.slice(0, 4)}-${canonical.slice(4, 8)}-${canonical.slice(8, 12)}`;
}

/** Document id for giftCodes/: codes are never stored in plain text there. */
export function giftCodeId(canonical: string): string {
  return createHash("sha256").update(`anya-gift:${canonical}`, "utf8").digest("hex");
}
