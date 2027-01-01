/**
 * Is there still an account behind this uid?
 *
 * Deleting an account (account.ts) is final, but news about it keeps
 * arriving: cancelling its Stripe subscription makes Stripe send a webhook,
 * the stores send renewals, and another device can hold an ID token that
 * stays valid for up to an hour. Every one of those paths writes to
 * users/{uid}, and a Firestore write creates the document if it is missing,
 * so each has to ask here first or the deleted record comes back.
 */
import { getAuth } from "firebase-admin/auth";

/** Only user-not-found means deleted. Any other failure propagates: treating
 *  an Auth outage as "deleted" would drop a paying customer's update. */
export function isUserNotFound(err: unknown): boolean {
  return (err as { code?: string }).code === "auth/user-not-found";
}

export async function accountExists(uid: string): Promise<boolean> {
  try {
    await getAuth().getUser(uid);
    return true;
  } catch (err) {
    if (isUserNotFound(err)) return false;
    throw err;
  }
}
