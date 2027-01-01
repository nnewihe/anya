"""The header's greeting, and the two steps in front of deleting an account."""

import os

import pytest

from conftest import make_claims, make_jwt, make_session

import auth


@pytest.mark.parametrize("name,email,expected", [
    ("Sam Player", "sp@example.com", "Hi, Sam"),
    ("  Sam  ", "sp@example.com", "Hi, Sam"),
    (None, "sam.player@example.com", "Hi, sam.player"),
    ("   ", "sam.player@example.com", "Hi, sam.player"),
    (None, "x7k2p9@privaterelay.appleid.com", "Hi there"),
    (None, "", "Hi there"),
])
def test_greeting(name, email, expected):
    session = make_session()
    session.email = email
    claims = make_claims()
    if name is not None:
        claims["name"] = name
    session.last_id_token = make_jwt(claims)
    assert auth.greeting(session) == expected


def test_an_unreadable_token_still_greets_by_email():
    session = make_session()
    session.email = "sam@example.com"
    session.last_id_token = "garbage"
    assert auth.greeting(session) == "Hi, sam"


@pytest.fixture
def dialogs():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PyQt6.QtWidgets")
    app = widgets.QApplication.instance() or widgets.QApplication([])
    import account_dialog
    yield account_dialog
    app.processEvents()


def test_delete_needs_the_word_typed(dialogs):
    d = dialogs.DeleteAccountDialog()
    for typed, allowed in (("", False), ("DELET", False), ("DELETE", True), (" delete ", True), ("DELETED", False)):
        d._typed.setText(typed)
        assert d._delete_btn.isEnabled() is allowed, typed


@pytest.fixture
def settings(dialogs, monkeypatch):
    """The Settings dialog with no network: loading does nothing."""
    monkeypatch.setattr(dialogs.AccountDialog, "_load", lambda self: None)
    monkeypatch.setattr(dialogs.QMessageBox, "information", lambda *a: shown.append(a[-1]))
    shown = []
    import authstore
    session = make_session()
    authstore.save(session)
    d = dialogs.AccountDialog(session)
    d.shown = shown
    return d


def test_a_deleted_account_is_signed_out_and_told_about_its_store_subscription(settings):
    import authstore
    settings._on_deleted({"ok": True, "storeSubscription": "google"})
    assert settings.signed_out and authstore.load() is None
    assert "Google Play" in settings.shown[0]


def test_a_failed_deletion_stays_signed_in(settings):
    import authstore
    settings._set_deleting(True)
    settings.reject()                      # Escape is ignored while deleting
    settings._on_delete_failed("Try again.")
    assert not settings.signed_out and authstore.load() is not None
    assert "not deleted" in settings._status.text()
    assert all(b.isEnabled() for b in settings._buttons)
