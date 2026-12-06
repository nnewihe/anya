// account.js — the sign-in block shared by redeem.html and delete-account.html.
//
// Firebase JS SDK (modular build) straight from Google's CDN: this site is
// static GitHub Pages with no bundler, and the CDN build is the one Google
// documents for exactly that. The version is pinned so a Firebase release can
// never change these pages under us.
//
// Everything in FIREBASE_CONFIG is public by design -- see
// desktop/firebase_config.py for why the Web API key is not a secret.
// For sign-in to work on a domain it must be listed under
// Firebase console -> Authentication -> Settings -> Authorized domains
// (localhost is there by default).

import { initializeApp } from "https://www.gstatic.com/firebasejs/12.6.0/firebase-app.js";
import {
  getAuth, onAuthStateChanged, signOut,
  GoogleAuthProvider, OAuthProvider,
  signInWithPopup, signInWithRedirect, getRedirectResult,
  signInWithEmailAndPassword, createUserWithEmailAndPassword,
  sendPasswordResetEmail, sendEmailVerification,
} from "https://www.gstatic.com/firebasejs/12.6.0/firebase-auth.js";
import {
  getFunctions, httpsCallable,
} from "https://www.gstatic.com/firebasejs/12.6.0/firebase-functions.js";

const FIREBASE_CONFIG = {
  apiKey: "AIzaSyAQDx6qI6uf7zJhg-g4HgAPlKvrd8S93xM",
  authDomain: "anya-tennis-61658.firebaseapp.com",
  projectId: "anya-tennis-61658",
};
const REGION = "us-central1";

const app = initializeApp(FIREBASE_CONFIG);
export const auth = getAuth(app);
const functions = getFunctions(app, REGION);

/** Call a callable Cloud Function and return its `data`. */
export async function call(name, data) {
  const res = await httpsCallable(functions, name)(data ?? {});
  return res.data;
}

export { signOut };

// ── Error text ─────────────────────────────────────────────────────────────
// People read these; Firebase's own messages ("Firebase: Error
// (auth/invalid-credential).") are not for them.
const AUTH_MESSAGES = {
  "auth/invalid-credential": "That email and password don't match an account.",
  "auth/wrong-password": "That email and password don't match an account.",
  "auth/user-not-found": "That email and password don't match an account.",
  "auth/invalid-email": "That doesn't look like an email address.",
  "auth/missing-password": "Enter your password.",
  "auth/weak-password": "Choose a password of at least 6 characters.",
  "auth/email-already-in-use": "There's already an account with that email. Sign in instead.",
  "auth/account-exists-with-different-credential":
    "You already have an Anya account with this email, made with a different sign-in method. Use that one.",
  "auth/too-many-requests": "Too many attempts. Wait a few minutes and try again.",
  "auth/network-request-failed": "Couldn't reach the server. Check your connection and try again.",
  "auth/unauthorized-domain": "Sign-in isn't enabled on this web address yet. Please email us.",
  "auth/operation-not-allowed": "That sign-in method isn't available yet. Try another.",
  "auth/user-disabled": "This account has been disabled. Please email us.",
};

export function authMessage(err) {
  return AUTH_MESSAGES[err?.code] ?? "Something went wrong signing in. Please try again.";
}

// Cancelled popups are the user changing their mind, not an error to show.
const SILENT = new Set(["auth/popup-closed-by-user", "auth/cancelled-popup-request",
                        "auth/user-cancelled"]);

// ── The sign-in block ──────────────────────────────────────────────────────
const ICONS = {
  google: `<svg viewBox="0 0 48 48" aria-hidden="true"><path fill="#FFC107" d="M43.6 20.5H42V20H24v8h11.3C33.7 32.7 29.3 36 24 36c-6.6 0-12-5.4-12-12s5.4-12 12-12c3.1 0 5.8 1.2 7.9 3.1l5.7-5.7C34 6.1 29.3 4 24 4 12.9 4 4 12.9 4 24s8.9 20 20 20 20-8.9 20-20c0-1.3-.1-2.4-.4-3.5z"/><path fill="#FF3D00" d="m6.3 14.7 6.6 4.8C14.7 15.1 19 12 24 12c3.1 0 5.8 1.2 7.9 3.1l5.7-5.7C34 6.1 29.3 4 24 4 16.3 4 9.7 8.3 6.3 14.7z"/><path fill="#4CAF50" d="M24 44c5.2 0 9.9-2 13.4-5.2l-6.2-5.2C29.2 35.1 26.7 36 24 36c-5.3 0-9.7-3.3-11.3-8l-6.5 5C9.5 39.6 16.2 44 24 44z"/><path fill="#1976D2" d="M43.6 20.5H42V20H24v8h11.3c-.8 2.2-2.2 4.2-4.1 5.6l6.2 5.2C37 39.2 44 34 44 24c0-1.3-.1-2.4-.4-3.5z"/></svg>`,
  apple: `<svg viewBox="0 0 24 24" aria-hidden="true" fill="currentColor"><path d="M16.37 12.6c-.02-2.3 1.88-3.4 1.96-3.46-1.07-1.56-2.73-1.78-3.32-1.8-1.41-.14-2.76.83-3.47.83-.72 0-1.82-.81-2.99-.79-1.54.02-2.96.9-3.75 2.27-1.6 2.78-.41 6.89 1.15 9.14.76 1.1 1.67 2.34 2.86 2.3 1.15-.05 1.58-.74 2.97-.74 1.38 0 1.77.74 2.98.72 1.23-.02 2.01-1.12 2.77-2.23.87-1.28 1.23-2.52 1.25-2.58-.03-.01-2.39-.92-2.41-3.66zM14.1 5.84c.63-.77 1.06-1.83.94-2.89-.91.04-2.01.61-2.66 1.37-.58.67-1.09 1.76-.96 2.8 1.02.08 2.05-.52 2.68-1.28z"/></svg>`,
};

const TEMPLATE = `
  <div data-part="out">
    <div class="providers">
      <button class="btn btn-alt" type="button" data-provider="google">${ICONS.google}<span>Continue with Google</span></button>
      <button class="btn btn-alt" type="button" data-provider="apple">${ICONS.apple}<span>Continue with Apple</span></button>
    </div>
    <div class="or">OR WITH EMAIL</div>
    <form data-part="email" novalidate>
      <div class="field">
        <label for="si-email">Email</label>
        <input id="si-email" type="email" autocomplete="email" required>
      </div>
      <div class="field">
        <label for="si-password">Password</label>
        <input id="si-password" type="password" autocomplete="current-password" required minlength="6">
      </div>
      <div class="btn-row"><button class="btn" type="submit" data-part="submit">Sign in</button></div>
    </form>
    <p class="meta">
      <span data-part="mode-text">New to Anya?</span>
      <button class="linkish" type="button" data-part="mode">Create an account</button>
      <span data-part="reset-wrap"> · <button class="linkish" type="button" data-part="reset">Forgot password?</button></span>
    </p>
  </div>
  <div data-part="in" hidden>
    <div class="signed-in">
      <span>Signed in as <strong data-part="who"></strong></span>
      <button class="linkish" type="button" data-part="signout">Use a different account</button>
    </div>
  </div>
  <div class="msg" data-part="msg" role="status" aria-live="polite"></div>
`;

/**
 * Render the sign-in block into `root` and call `onUser(user|null)` whenever
 * the signed-in user changes. Returns nothing; everything else goes through
 * `auth` and `call`.
 */
export function mountSignIn(root, onUser) {
  root.innerHTML = TEMPLATE;
  const $ = (name) => root.querySelector(`[data-part="${name}"]`);
  const msg = $("msg");
  let creating = false;

  const say = (text, kind = "error") => { msg.className = `msg ${kind}`; msg.textContent = text; };
  const clear = () => { msg.textContent = ""; };
  const busy = (on) => root.querySelectorAll("button, input").forEach((el) => { el.disabled = on; });

  function setMode(create) {
    creating = create;
    $("submit").textContent = create ? "Create account" : "Sign in";
    $("mode-text").textContent = create ? "Already have an account?" : "New to Anya?";
    $("mode").textContent = create ? "Sign in" : "Create an account";
    $("reset-wrap").hidden = create;
    root.querySelector("#si-password").autocomplete = create ? "new-password" : "current-password";
    clear();
  }
  $("mode").addEventListener("click", () => setMode(!creating));

  async function withProvider(kind) {
    const provider = kind === "google" ? new GoogleAuthProvider() : new OAuthProvider("apple.com");
    if (kind === "apple") { provider.addScope("email"); provider.addScope("name"); }
    clear(); busy(true);
    try {
      await signInWithPopup(auth, provider);
    } catch (err) {
      // Some browsers (in-app webviews, strict popup blockers) refuse popups;
      // a full-page redirect works there, and getRedirectResult below picks
      // it up when the page loads again.
      if (err?.code === "auth/popup-blocked" ||
          err?.code === "auth/operation-not-supported-in-this-environment") {
        await signInWithRedirect(auth, provider);
        return;
      }
      if (!SILENT.has(err?.code)) say(authMessage(err));
    } finally {
      busy(false);
    }
  }
  root.querySelectorAll("[data-provider]").forEach((b) =>
    b.addEventListener("click", () => withProvider(b.dataset.provider)));

  $("email").addEventListener("submit", async (e) => {
    e.preventDefault();
    const email = root.querySelector("#si-email").value.trim();
    const password = root.querySelector("#si-password").value;
    if (!email) { say("Enter your email address."); return; }
    if (!password) { say("Enter your password."); return; }
    clear(); busy(true);
    try {
      if (creating) {
        const cred = await createUserWithEmailAndPassword(auth, email, password);
        // Not awaited on purpose: a failed verification email must not
        // block someone who has just made an account.
        sendEmailVerification(cred.user).catch(() => {});
      } else {
        await signInWithEmailAndPassword(auth, email, password);
      }
    } catch (err) {
      say(authMessage(err));
    } finally {
      busy(false);
    }
  });

  $("reset").addEventListener("click", async () => {
    const email = root.querySelector("#si-email").value.trim();
    if (!email) { say("Enter your email address above, then press Forgot password again.", "info"); return; }
    try {
      await sendPasswordResetEmail(auth, email);
      say(`If there's an account for ${email}, a reset link is on its way.`, "info");
    } catch (err) {
      say(authMessage(err));
    }
  });

  $("signout").addEventListener("click", () => signOut(auth));

  getRedirectResult(auth).catch((err) => { if (!SILENT.has(err?.code)) say(authMessage(err)); });

  onAuthStateChanged(auth, (user) => {
    $("out").hidden = !!user;
    $("in").hidden = !user;
    if (user) {
      $("who").textContent = user.email || "your Apple or Google account";
      clear();
    }
    onUser(user);
  });
}

/** Format a server timestamp (ISO string, epoch ms, or epoch s) as "3 March 2027". */
export function formatDate(value) {
  let ms;
  if (typeof value === "number") ms = value < 1e12 ? value * 1000 : value;
  else if (value && typeof value === "object" && "_seconds" in value) ms = value._seconds * 1000;
  else ms = Date.parse(value);
  if (!Number.isFinite(ms)) return null;
  return new Date(ms).toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" });
}
