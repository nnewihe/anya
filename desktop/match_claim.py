"""
match_claim.py — may this match be processed? Asked once, before a render.

The free tier is one match per rolling 60 days, shared with the phone apps and
counted on the server (functions/src/quota.ts, `claimMatch`). This module is
the desktop's side of that: one call, made from a worker thread when the user
presses Build / Render and BEFORE the render starts. Never from inside a
render -- see entitlement.py's docstring: once a reel is under way, it
finishes.

Rules, in order:

  * Premium under offline grace (EntState.GRACE): no call at all. Offline
    Premium users keep working exactly as before.
  * Premium verified online (ENTITLED): call -- the answer is `unlimited` --
    but if the network has dropped since launch, re-check the cached claim
    offline and let the render go ahead when grace still holds.
  * Everyone else signed in (FREE, EXPIRED): the server decides. Offline means
    no: a free match cannot be counted without the network.

The match id is random (uuid4), carries nothing about the video, and is
remembered per input file in app data, so building the reel and then the
scoreboard for the same match -- or re-running after a cancel -- is one match,
not two. claimMatch is idempotent per id.

No Qt here; authworker.ClaimMatchWorker runs this on a QThread.
"""

import datetime
import json
import os
import uuid

import auth
import entitlement as ent_mod
import functions_client
import applog
from applog import logger
from entitlement import EntState

PLATFORM = "desktop"
_IDS_FILE = "match_ids.json"
_MAX_IDS = 200   # oldest dropped first; a re-render of a match from 200 ago re-claims


class Outcome:
    """The answer, plus what the UI needs to say about it."""

    # kinds
    UNLIMITED = "unlimited"         # Premium, server confirmed
    FREE = "free"                   # the free match was (or already had been) spent on this one
    GRACE = "grace"                 # Premium offline under grace; no call made
    REFUSED = "refused"             # free match already used; next_free_at says when
    OFFLINE = "offline"             # couldn't reach the server and nothing to fall back on
    SIGNED_OUT = "signed_out"
    ERROR = "error"

    def __init__(self, kind, allowed, next_free_at=None, message=""):
        self.kind = kind
        self.allowed = allowed
        self.next_free_at = next_free_at
        self.message = message

    def __repr__(self):
        return f"<Outcome {self.kind} allowed={self.allowed} next={self.next_free_at}>"


# ── Dates and copy ─────────────────────────────────────────────────────────

def format_date(unix_seconds):
    """'3 February 2027'. Built by hand rather than with %-d, which is a
    glibc/BSD extension that Windows' strftime rejects."""
    if not unix_seconds:
        return ""
    d = datetime.datetime.fromtimestamp(int(unix_seconds))
    return f"{d.day} {d.strftime('%B %Y')}"


def refusal_message(next_free_at):
    when = format_date(next_free_at)
    if when:
        return f"Your free match is used — next one on {when}."
    return "Your free match is used."


OFFLINE_MESSAGE = ("Connect to the internet to make this reel. Free matches "
                   "are counted online; nothing about your video is sent.")


# ── Match ids ──────────────────────────────────────────────────────────────

def _ids_path():
    return os.path.join(str(applog.app_data_dir()), _IDS_FILE)


def _load_ids():
    try:
        with open(_ids_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def match_id_for(video_path):
    """A stable random id for this input file, created on first use.

    Keyed on the resolved path so the Highlight Reel tab (first chapter) and
    the Scoreboard tab (the same file) agree. The key never leaves this
    machine; only the uuid does.
    """
    key = os.path.normcase(os.path.realpath(video_path)) if video_path else ""
    ids = _load_ids()
    if key and key in ids:
        return ids[key]
    match_id = str(uuid.uuid4())
    if not key:
        return match_id
    ids[key] = match_id
    if len(ids) > _MAX_IDS:
        for old in list(ids)[: len(ids) - _MAX_IDS]:
            del ids[old]
    try:
        os.makedirs(os.path.dirname(_ids_path()), exist_ok=True)
        with open(_ids_path(), "w", encoding="utf-8") as f:
            json.dump(ids, f)
    except OSError as exc:
        # Not fatal: the claim still works, a later re-render just asks again.
        logger().info("could not save match id: %s", exc)
    return match_id


# ── The decision ───────────────────────────────────────────────────────────

def _is_network(exc):
    if isinstance(exc, functions_client.FunctionError):
        return exc.status == "unavailable"
    if isinstance(exc, auth.AuthError):
        return exc.code == "NETWORK"
    return False


def claim(state, session, match_id, *, token_fn, call=None, now=None):
    """Decide whether a render may start. Blocking; run it off the GUI thread.

    `state` is the EntState the app is currently running under. `token_fn`
    turns the session into a fresh ID token (authworker.fresh_id_token);
    `call` defaults to functions_client.claim_match. Both are parameters so
    the tests can stand in for the network.
    """
    call = call or functions_client.claim_match

    if state is EntState.GRACE:
        return Outcome(Outcome.GRACE, True)

    if session is None:
        # The ANYA_FAKE_ENTITLED development override runs with no session.
        if state is EntState.ENTITLED:
            return Outcome(Outcome.UNLIMITED, True)
        return Outcome(Outcome.SIGNED_OUT, False,
                       message="Sign in to make a reel.")

    try:
        result = call(token_fn(session), match_id, PLATFORM)
    except (functions_client.FunctionError, auth.AuthError) as exc:
        if _is_network(exc):
            # Premium that was online at launch: same grace rules as a launch
            # with no network. Anyone else needs the server to count the match.
            if state.is_premium:
                offline = ent_mod.evaluate(session, now=now, online_ok=False)
                if offline.is_premium:
                    logger().info("claimMatch offline; premium grace applies")
                    return Outcome(Outcome.GRACE, True)
            return Outcome(Outcome.OFFLINE, False, message=OFFLINE_MESSAGE)
        logger().info("claimMatch failed: %s", exc)
        return Outcome(Outcome.ERROR, False,
                       message=getattr(exc, "message", "") or "That didn't work. Please try again.")

    result = result or {}
    next_free_at = result.get("nextFreeAt")
    if result.get("ok"):
        if result.get("unlimited"):
            return Outcome(Outcome.UNLIMITED, True)
        return Outcome(Outcome.FREE, True, next_free_at=next_free_at)
    return Outcome(Outcome.REFUSED, False, next_free_at=next_free_at,
                   message=refusal_message(next_free_at))
