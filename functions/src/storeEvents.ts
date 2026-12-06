/**
 * Idempotency for App Store and Play notifications -- the same lock the Stripe
 * webhook uses (webhook.ts claimEvent), on its own collection.
 *
 * Both stores retry until they get a 2xx, so a retry of an event we already
 * applied has to be a no-op. Only ALREADY_EXISTS means "seen it": any other
 * failure propagates, so a Firestore blip makes the store retry rather than
 * silently dropping the event.
 */
import { FieldValue, getFirestore } from "firebase-admin/firestore";

export async function claimStoreEvent(id: string, type: string): Promise<boolean> {
  try {
    await getFirestore().doc(`storeEvents/${id}`).create({
      type, at: FieldValue.serverTimestamp(),
    });
    return true;
  } catch (err) {
    const code = (err as { code?: number | string }).code;
    if (code === 6 || code === "already-exists") return false;
    throw err;
  }
}

export async function releaseStoreEvent(id: string): Promise<void> {
  await getFirestore().doc(`storeEvents/${id}`).delete().catch(() => {});
}
