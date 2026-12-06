"""
account_info.py — what the account dialog says, worked out from getEntitlement.

Pure, so the tests can cover every billing source without a QApplication;
account_dialog.py only lays the answer out.

Premium can now be paid through Stripe (this app), the App Store or Google
Play, or come from a gift code, a beta grant or a comp. Desktop shows every
one of them read-only and only ever sells through Stripe. When the source is a
store, the Stripe portal and the 14-day refund are hidden: neither can touch a
store subscription, and offering them would invite a second subscription on
top of the first.
"""

from match_claim import format_date

APPLE_MANAGE_URL = "https://apps.apple.com/account/subscriptions"
GOOGLE_MANAGE_URL = "https://play.google.com/store/account/subscriptions"

_STORES = {
    "apple": ("the App Store", "MANAGE IN THE APP STORE", APPLE_MANAGE_URL),
    "google": ("Google Play", "MANAGE IN GOOGLE PLAY", GOOGLE_MANAGE_URL),
}
_PLAN_NAMES = {"annual": "Annual", "monthly": "Monthly"}
_SOURCE_NAMES = {
    "grandfathered": "Beta tester — free for a year",
    "comp": "Complimentary",
    "gift": "Premium gift",
}


class Summary:
    def __init__(self):
        self.premium = False
        self.source = None
        self.plan_line = ""
        self.free_line = ""          # free-plan quota status; "" when Premium
        self.manage = None           # "portal" | "url" | None
        self.manage_label = "MANAGE SUBSCRIPTION"
        self.manage_url = None
        self.refund_allowed = False  # the 14-day Stripe refund may be offered
        self.show_plans = False      # offer the pricing page


def free_match_line(free_match):
    fm = free_match or {}
    if fm.get("available"):
        return "Free plan: 1 free match available."
    when = format_date(fm.get("nextFreeAt"))
    if when:
        return f"Free plan: your free match is used — next one on {when}."
    return ""


def summarize(info):
    info = info or {}
    ent = info.get("entitlement") or {}
    s = Summary()
    s.source = info.get("source") or ent.get("source")
    s.premium = bool(ent.get("active"))
    until = ent.get("until")

    if not s.premium:
        s.plan_line = "Free plan · 1 match every 2 months"
        s.free_line = free_match_line(info.get("freeMatch"))
        s.show_plans = True
        if info.get("trialUsed") is False:
            s.plan_line += " · Premium starts with 14 days free"
        return s

    if s.source in _STORES:
        store, label, default_url = _STORES[s.source]
        line = f"Premium · billed through {store}"
        if until:
            line += f" · paid through {format_date(until)}"
        s.plan_line = line
        s.manage = "url"
        s.manage_label = label
        s.manage_url = info.get("manageUrl") or default_url
        return s

    if s.source in _SOURCE_NAMES:
        # No Stripe subscription behind these, so the portal would be empty.
        s.plan_line = f"{_SOURCE_NAMES[s.source]} · through {format_date(until) or '—'}"
        return s

    # Stripe (or a source this build doesn't know yet, treated as Stripe as
    # before).
    name = _PLAN_NAMES.get(info.get("plan"), "Subscription")
    status = info.get("status") or ""
    period_end = format_date(info.get("currentPeriodEnd")) or "—"
    if status == "trialing":
        verb = "Trial ends" if info.get("cancelAtPeriodEnd") else "Free trial · first payment"
        line = f"{name} · {verb} {period_end}"
    else:
        verb = "Ends" if info.get("cancelAtPeriodEnd") else "Renews"
        line = f"{name} · {verb} {period_end}"
    if status == "past_due":
        line += "  ·  There's a problem with your card — please update it."
    s.plan_line = line
    s.manage = "portal"
    s.refund_allowed = True
    return s
