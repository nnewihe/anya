"""match_claim.claim() — the one free-tier check before a render.

The network is stood in for at both seams claim() takes: `token_fn` (what
authworker.fresh_id_token would do) and `call` (functions_client.claim_match).
"""

import pytest

from conftest import DAY, NOW, make_session

import auth
import functions_client
import match_claim
from entitlement import EntState
from match_claim import Outcome


class FakeCall:
    def __init__(self, result=None, exc=None):
        self.result, self.exc, self.calls = result, exc, []

    def __call__(self, token, match_id, platform):
        self.calls.append((token, match_id, platform))
        if self.exc is not None:
            raise self.exc
        return self.result


def token_fn(session):
    return "id-token"


def offline_token_fn(session):
    raise auth.AuthError("NETWORK", "offline")


def claim(state, session, call, *, tf=token_fn, now=NOW):
    return match_claim.claim(state, session, "match-1", token_fn=tf, call=call, now=now)


# ── Premium ────────────────────────────────────────────────────────────────

def test_grace_makes_no_call_at_all():
    call = FakeCall(exc=AssertionError("must not be called"))
    out = claim(EntState.GRACE, make_session(), call)
    assert out.allowed and out.kind == Outcome.GRACE
    assert call.calls == []


def test_entitled_online_is_unlimited():
    call = FakeCall({"ok": True, "unlimited": True})
    out = claim(EntState.ENTITLED, make_session(), call)
    assert out.allowed and out.kind == Outcome.UNLIMITED
    assert call.calls == [("id-token", "match-1", "desktop")]


@pytest.mark.parametrize("tf,call", [
    (token_fn, FakeCall(exc=functions_client.FunctionError("unavailable", "offline"))),
    (offline_token_fn, FakeCall({"ok": True})),
])
def test_entitled_user_who_lost_the_network_renders_under_grace(tf, call):
    # Token issued at NOW, checked a day later: well inside the 14-day window.
    out = claim(EntState.ENTITLED, make_session(), call, tf=tf, now=NOW + DAY)
    assert out.allowed and out.kind == Outcome.GRACE


def test_entitled_offline_past_grace_is_not_let_through():
    call = FakeCall(exc=functions_client.FunctionError("unavailable", "offline"))
    out = claim(EntState.ENTITLED, make_session(), call, now=NOW + 20 * DAY)
    assert not out.allowed and out.kind == Outcome.OFFLINE


def test_dev_override_with_no_session_is_allowed_only_when_entitled():
    assert claim(EntState.ENTITLED, None, FakeCall()).allowed
    out = claim(EntState.FREE, None, FakeCall())
    assert not out.allowed and out.kind == Outcome.SIGNED_OUT


# ── Free ───────────────────────────────────────────────────────────────────

def test_free_match_available_is_allowed():
    call = FakeCall({"ok": True, "free": True, "nextFreeAt": NOW + 60 * DAY})
    out = claim(EntState.FREE, make_session(ent=None), call)
    assert out.allowed and out.kind == Outcome.FREE
    assert out.next_free_at == NOW + 60 * DAY


def test_retry_of_an_already_claimed_match_is_allowed():
    # The server answers {ok: true} with neither flag for the same matchId.
    out = claim(EntState.FREE, make_session(ent=None), FakeCall({"ok": True}))
    assert out.allowed and out.kind == Outcome.FREE


def test_free_match_used_is_refused_with_the_date():
    nxt = NOW + 30 * DAY
    out = claim(EntState.FREE, make_session(ent=None), FakeCall({"ok": False, "nextFreeAt": nxt}))
    assert not out.allowed and out.kind == Outcome.REFUSED
    assert out.next_free_at == nxt
    assert out.message.startswith("Your free match is used — next one on ")
    assert match_claim.format_date(nxt) in out.message


def test_expired_subscriber_is_treated_as_free():
    out = claim(EntState.EXPIRED, make_session(ent_exp=NOW - DAY),
                FakeCall({"ok": False, "nextFreeAt": NOW + DAY}))
    assert out.kind == Outcome.REFUSED


def test_free_user_offline_is_refused_not_waved_through():
    # Even with a token that WOULD be inside grace if it carried a claim.
    call = FakeCall(exc=functions_client.FunctionError("unavailable", "offline"))
    out = claim(EntState.FREE, make_session(ent=None), call)
    assert not out.allowed and out.kind == Outcome.OFFLINE
    assert "internet" in out.message


def test_server_error_is_refused_with_its_message():
    call = FakeCall(exc=functions_client.FunctionError("unauthenticated", "Please sign in again."))
    out = claim(EntState.FREE, make_session(ent=None), call)
    assert not out.allowed and out.kind == Outcome.ERROR
    assert out.message == "Please sign in again."


def test_revoked_refresh_token_is_an_error_not_grace():
    def rejected(session):
        raise auth.AuthError("TOKEN_EXPIRED", "Please sign in again.")
    out = claim(EntState.ENTITLED, make_session(), FakeCall(), tf=rejected)
    assert not out.allowed and out.kind == Outcome.ERROR


# ── Match ids ──────────────────────────────────────────────────────────────

def test_match_id_is_stable_per_file_and_random_across_files(tmp_path):
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    a.write_bytes(b""), b.write_bytes(b"")
    first = match_claim.match_id_for(str(a))
    assert match_claim.match_id_for(str(a)) == first
    assert match_claim.match_id_for(str(b)) != first
    import uuid
    uuid.UUID(first)   # a bare uuid: nothing about the file goes to the server
    assert "a.mp4" not in first


def test_match_ids_survive_a_restart(tmp_path):
    v = tmp_path / "match.mp4"
    v.write_bytes(b"")
    first = match_claim.match_id_for(str(v))
    # A "restart" is just a fresh read of the file in app data.
    assert match_claim._load_ids()
    assert match_claim.match_id_for(str(v)) == first


def test_refusal_message_without_a_date():
    assert match_claim.refusal_message(None) == "Your free match is used."
