"""account_info.summarize() — what the account dialog shows per billing source,
and redeem_and_refresh(), the gift-code path."""

import pytest

from conftest import DAY, NOW, make_claims, make_jwt, make_session

import account_info
import functions_client
from entitlement import EntState


def info(**kw):
    base = {"entitlement": {"active": True, "until": NOW + 30 * DAY, "source": "stripe"},
            "plan": "annual", "status": "active", "currentPeriodEnd": NOW + 30 * DAY,
            "cancelAtPeriodEnd": False, "refund": {"eligible": False}}
    base.update(kw)
    return base


@pytest.mark.parametrize("source,store,url", [
    ("apple", "the App Store", "https://apps.apple.com/account/subscriptions"),
    ("google", "Google Play", "https://play.google.com/store/account/subscriptions?sku=x"),
])
def test_store_billing_is_read_only_with_a_manage_link(source, store, url):
    s = account_info.summarize(info(
        source=source, manageUrl=url,
        entitlement={"active": True, "until": NOW, "source": source},
        refund={"eligible": True, "deadline": NOW}))
    assert f"billed through {store}" in s.plan_line
    assert s.manage == "url" and s.manage_url == url
    assert not s.refund_allowed       # the Stripe refund can't touch a store sub
    assert not s.show_plans           # and no second subscription on top


def test_store_without_manage_url_falls_back_to_the_store_page():
    s = account_info.summarize(info(source="apple", manageUrl=None,
                                    entitlement={"active": True, "source": "apple"}))
    assert s.manage_url == account_info.APPLE_MANAGE_URL


def test_stripe_keeps_the_portal_and_the_refund():
    s = account_info.summarize(info(source="stripe"))
    assert s.manage == "portal" and s.refund_allowed
    assert s.plan_line.startswith("Annual · Renews")


def test_stripe_trial_says_when_the_first_payment_is():
    s = account_info.summarize(info(status="trialing"))
    assert "Free trial" in s.plan_line


def test_source_falls_back_to_the_entitlement_field():
    s = account_info.summarize(info(entitlement={"active": True, "source": "google"}))
    assert s.manage == "url"


def test_gift_has_no_portal():
    s = account_info.summarize(info(source="gift", entitlement={"active": True, "source": "gift",
                                                                "until": NOW}))
    assert s.plan_line.startswith("Premium gift")
    assert s.manage is None and not s.refund_allowed


def test_free_plan_with_a_match_available():
    s = account_info.summarize({"entitlement": {"active": False}, "source": None,
                                "freeMatch": {"available": True, "nextFreeAt": None},
                                "trialUsed": False})
    assert not s.premium and s.show_plans
    assert s.free_line == "Free plan: 1 free match available."
    assert "14 days free" in s.plan_line
    assert s.manage is None


def test_free_plan_with_the_match_used_gives_the_date():
    s = account_info.summarize({"entitlement": {"active": False},
                                "freeMatch": {"available": False, "nextFreeAt": NOW + 10 * DAY},
                                "trialUsed": True})
    assert "next one on" in s.free_line
    assert "14 days free" not in s.plan_line


# ── Gift redeem ────────────────────────────────────────────────────────────

def test_redeem_refreshes_the_token_so_the_gift_applies_now(monkeypatch):
    import authworker
    s = make_session(ent=None)
    monkeypatch.setattr(authworker, "fresh_id_token", lambda session: "id-token")
    seen = {}

    def redeem(token, code):
        seen["args"] = (token, code)
        return {"months": 3, "until": NOW + 90 * DAY}

    def refresh(refresh_token):
        # Wall clock, not NOW: redeem_and_refresh evaluates against real time.
        import time
        return {"id_token": make_jwt(make_claims(ent_exp=int(time.time()) + 90 * DAY)),
                "refresh_token": "r2", "uid": "uid-123", "email": "coach@example.com"}

    result, ent = authworker.redeem_and_refresh(s, "ANYA-7K3M-QX9P-2HDR",
                                                redeem=redeem, refresh=refresh)
    assert seen["args"] == ("id-token", "ANYA-7K3M-QX9P-2HDR")
    assert result["months"] == 3
    assert s.refresh_token == "r2"
    assert ent.state is EntState.ENTITLED


@pytest.mark.parametrize("status,needle", [
    ("not-found", "wasn't recognised"),
    ("failed-precondition", "already redeemed"),
])
def test_gift_errors_are_worded(status, needle):
    import authworker
    exc = functions_client.FunctionError(status, "This code has already redeemed.")
    msg = authworker.gift_error_message(exc)
    assert needle in msg


def test_new_callables_send_the_contract(monkeypatch):
    seen = {}

    def _call(name, id_token, data=None, opener=None):
        seen[name] = data
        return {"ok": True}

    monkeypatch.setattr(functions_client, "call", _call)
    functions_client.claim_match("tok", "m-1")
    functions_client.redeem_gift_code("tok", "ANYA-1")
    assert seen["claimMatch"] == {"matchId": "m-1", "platform": "desktop"}
    assert seen["redeemGiftCode"] == {"code": "ANYA-1"}
