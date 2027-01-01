"""
account_dialog.py — Settings: plan, renewal, refund, log out, delete account.

Everything money-related that is not the gate. Deliberately a small dialog
rather than a third tab: it is somewhere you go once a year, and a tab would
put billing permanently beside the two things the app is actually for.

Stripe's own hosted billing portal does the heavy lifting for card changes,
invoices and cancel-at-period-end, so the only thing built here is the piece
Stripe has no opinion about: the one-time 14-day full refund.

That button appears only when the server says it should. The server checks the
same conditions again when it is pressed — hiding it is a courtesy to the user,
not the enforcement. See functions/src/callables.ts.

Deleting the account is final, so it is asked twice: the dialog says what goes
and what stays, and its button does nothing until DELETE is typed.
"""

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QVBoxLayout,
)

import auth
import authstore
import authworker
import firebase_config as cfg
from theme import (
    OUTLINE, SURFACE, TEXT_DIM, WHITE, YELLOW, danger_btn_css, ghost_btn_css,
    line_edit_css, primary_btn_css,
)


def _date(unix_seconds):
    if not unix_seconds:
        return "—"
    import datetime
    return datetime.datetime.fromtimestamp(int(unix_seconds)).strftime("%-d %B %Y")


_PLAN_NAMES = {"annual": "Annual", "monthly": "Monthly"}
_SOURCE_NAMES = {
    "grandfathered": "Beta tester — free for a year",
    "comp": "Complimentary",
}


_STORE_NOTES = {
    "apple": ("Your App Store subscription is still active. Cancel it on your iPhone, in "
              "Settings › your name › Subscriptions, so you aren't charged again."),
    "google": ("Your Google Play subscription is still active. Cancel it in the Play "
               "Store, under Payments & subscriptions, so you aren't charged again."),
}

CONFIRM_WORD = "DELETE"

# The main window's blanket `QWidget { background }` rule reaches the labels in
# here too, and would paint a black box behind each one.
_DIALOG_CSS = f"QDialog {{ background: {SURFACE}; }} QLabel {{ background: transparent; }}"


class DeleteAccountDialog(QDialog):
    """The last warning. exec() is Accepted only once DELETE has been typed."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Delete account")
        self.setFixedWidth(460)
        self.setStyleSheet(_DIALOG_CSS)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(12)

        def text(words, css):
            label = QLabel(words)
            label.setWordWrap(True)
            label.setStyleSheet(f"color: {WHITE}; {css}")
            lay.addWidget(label)
            # A fixed-width dialog sizes itself from one-line hints and then
            # clips wrapped text, so give each label the height it needs.
            label.ensurePolished()
            label.setMinimumHeight(label.heightForWidth(self.width() - 48))

        text("Delete your account?", "font-size: 17px; font-weight: 700;")
        text("This is final and can't be undone.", "font-size: 13px; font-weight: 700;")
        text("Your account is deleted from our server. A subscription bought on this "
             "computer ends right away, without an automatic refund. One bought on a "
             "phone has to be cancelled in the App Store or Google Play.\n\n"
             "The videos and reels on this computer stay.", "font-size: 13px;")
        text("Are you sure you want to delete your account? "
             f"Type {CONFIRM_WORD} to confirm.", "font-size: 13px; font-weight: 700;")

        self._typed = QLineEdit()
        self._typed.setPlaceholderText(CONFIRM_WORD)
        self._typed.setStyleSheet(line_edit_css())
        self._typed.textChanged.connect(self._on_typed)
        lay.addWidget(self._typed)

        row = QHBoxLayout()
        row.addStretch()
        # Default, so Return and Escape both keep the account.
        keep = QPushButton("KEEP MY ACCOUNT")
        keep.setStyleSheet(primary_btn_css())
        keep.setDefault(True)
        keep.clicked.connect(self.reject)
        self._delete_btn = QPushButton("DELETE FOREVER")
        self._delete_btn.setStyleSheet(danger_btn_css())
        self._delete_btn.setAutoDefault(False)
        self._delete_btn.setEnabled(False)
        self._delete_btn.clicked.connect(self.accept)
        for btn, width in ((keep, 180), (self._delete_btn, 160)):
            btn.setFixedSize(width, 38)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            row.addWidget(btn)
        lay.addLayout(row)

    def _on_typed(self, text):
        self._delete_btn.setEnabled(text.strip().upper() == CONFIRM_WORD)


class AccountDialog(QDialog):
    """`signed_out` is checked by the caller after exec() to know whether to
    drop back to the gate."""

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self._session = session
        self._worker = None
        self.signed_out = False
        self._deleting = False

        self.setWindowTitle("Anya Tennis — Settings")
        self.setMinimumWidth(430)
        self._setup_ui()
        self._load()

    def _setup_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(10)

        name = auth.display_name(self._session)
        email = self._session.email
        who = QLabel(name or email or "Signed in")
        who.setTextFormat(Qt.TextFormat.PlainText)   # a name could hold markup
        who.setStyleSheet(f"color: {WHITE}; font-size: 15px; font-weight: 700;")
        lay.addWidget(who)
        if name and email:
            address = QLabel(email)
            address.setTextFormat(Qt.TextFormat.PlainText)
            address.setStyleSheet(f"color: {TEXT_DIM}; font-size: 12px;")
            lay.addWidget(address)

        self._plan = QLabel("Loading your subscription…")
        self._plan.setWordWrap(True)
        self._plan.setStyleSheet(f"color: {TEXT_DIM}; font-size: 12px;")
        lay.addWidget(self._plan)

        lay.addSpacing(8)

        self._portal_btn = QPushButton("MANAGE SUBSCRIPTION")
        self._portal_btn.setStyleSheet(ghost_btn_css())
        self._portal_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._portal_btn.setFixedHeight(36)
        self._portal_btn.setToolTip(
            "Opens Stripe in your browser to change your card, see invoices, "
            "or cancel at the end of the period.")
        self._portal_btn.clicked.connect(self._open_portal)
        lay.addWidget(self._portal_btn)

        # Built hidden and added in place, so it can appear without reflowing
        # the dialog once the server answers — same reasoning as the update
        # banner in app.py.
        self._refund_btn = QPushButton("CANCEL & REFUND")
        self._refund_btn.setStyleSheet(danger_btn_css())
        self._refund_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._refund_btn.setFixedHeight(36)
        self._refund_btn.setVisible(False)
        self._refund_btn.clicked.connect(self._refund)
        lay.addWidget(self._refund_btn)

        self._refund_note = QLabel("")
        self._refund_note.setWordWrap(True)
        self._refund_note.setVisible(False)
        self._refund_note.setStyleSheet(f"color: {YELLOW}; font-size: 11px;")
        lay.addWidget(self._refund_note)

        lay.addSpacing(6)

        row = QHBoxLayout()
        signout = QPushButton("LOG OUT")
        signout.setStyleSheet(ghost_btn_css())
        signout.setCursor(Qt.CursorShape.PointingHandCursor)
        signout.clicked.connect(self._sign_out)
        row.addWidget(signout)

        everywhere = QPushButton("LOG OUT EVERYWHERE")
        everywhere.setStyleSheet(ghost_btn_css())
        everywhere.setCursor(Qt.CursorShape.PointingHandCursor)
        everywhere.setToolTip(
            "Logs you out on every device. Use this if you think someone "
            "else has access to your account.")
        everywhere.clicked.connect(self._sign_out_everywhere)
        row.addWidget(everywhere)
        row.addStretch()

        close = QPushButton("CLOSE")
        close.setStyleSheet(ghost_btn_css())
        close.setCursor(Qt.CursorShape.PointingHandCursor)
        close.clicked.connect(self.accept)
        row.addWidget(close)
        lay.addLayout(row)

        line = QFrame()
        line.setFixedHeight(1)
        line.setStyleSheet(f"background: {OUTLINE}; border: none;")
        lay.addSpacing(6)
        lay.addWidget(line)
        lay.addSpacing(6)

        delete = QPushButton("DELETE ACCOUNT")
        delete.setStyleSheet(danger_btn_css())
        delete.setCursor(Qt.CursorShape.PointingHandCursor)
        delete.setFixedSize(160, 36)
        delete.setAutoDefault(False)
        delete.clicked.connect(self._delete_account)
        lay.addWidget(delete)

        self._buttons = (self._portal_btn, self._refund_btn, signout,
                         everywhere, close, delete)

        self._status = QLabel("")
        self._status.setWordWrap(True)
        self._status.setStyleSheet(f"color: {TEXT_DIM}; font-size: 11px;")
        lay.addWidget(self._status)

        self.setStyleSheet(_DIALOG_CSS)

    # ── Loading ────────────────────────────────────────────────────────────

    def _load(self):
        self._worker = authworker.fetch_account(
            self, self._session, self._on_loaded, self._on_failed)
        self._worker.finished.connect(self._release_worker)

    def _on_loaded(self, info):
        source = (info.get("entitlement") or {}).get("source")
        plan = info.get("plan")
        until = (info.get("entitlement") or {}).get("until")

        if not plan and not info.get("status") and not (info.get("entitlement") or {}).get("active"):
            # Signed in but never subscribed: reachable from the pricing screen.
            self._plan.setText("No subscription.")
            self._portal_btn.setVisible(False)
        elif source in _SOURCE_NAMES:
            # A grandfathered or comped account has no Stripe subscription, so
            # "Manage subscription" would open a portal with nothing in it.
            self._plan.setText(f"{_SOURCE_NAMES[source]} · through {_date(until)}")
            self._portal_btn.setVisible(False)
        else:
            name = _PLAN_NAMES.get(plan, "Subscription")
            status = info.get("status") or ""
            renew = ("Ends" if info.get("cancelAtPeriodEnd") else "Renews")
            line = f"{name} · {renew} {_date(info.get('currentPeriodEnd'))}"
            if status == "past_due":
                line += "  ·  There's a problem with your card — please update it."
            self._plan.setText(line)

        refund = info.get("refund") or {}
        if refund.get("eligible"):
            self._refund_btn.setVisible(True)
            self._refund_note.setVisible(True)
            self._refund_note.setText(
                f"You can cancel for a full refund until {_date(refund.get('deadline'))}. "
                "This offer can only be used once.")
        elif refund.get("reason") == "already_used":
            self._refund_note.setVisible(True)
            self._refund_note.setStyleSheet(f"color: {TEXT_DIM}; font-size: 11px;")
            self._refund_note.setText("The one-time refund has already been used on this account.")

    def _on_failed(self, message):
        self._plan.setText(
            "Couldn't load your subscription details. You can still use the app.")
        self._status.setText(message)

    # ── Actions ────────────────────────────────────────────────────────────

    def _open_portal(self):
        self._status.setText("Opening Stripe in your browser…")
        # functions_client.create_portal_session already unwraps the response
        # and hands back the URL STRING -- it is the one callable that does,
        # while cancel_and_refund, revoke_sessions and get_entitlement all
        # return the whole dict. Unwrapping it a second time here is what threw
        # "'str' object has no attribute 'get'" the first time anyone pressed
        # Manage Subscription against a real subscription.
        self._worker = authworker.open_portal(
            self, self._session, self._open, self._on_action_failed)
        self._worker.finished.connect(self._release_worker)

    def _open(self, url):
        self._status.setText("")
        if url:
            QDesktopServices.openUrl(QUrl(url))

    def _refund(self):
        confirm = QMessageBox(self)
        confirm.setWindowTitle("Cancel and refund")
        confirm.setText(
            "Cancel your subscription and refund what you paid?\n\n"
            "Your subscription ends straight away and the full amount goes back "
            "to your card, usually within a few business days.\n\n"
            "This offer can only be used once — if you subscribe again later, "
            "it won't be available.")
        confirm.setStandardButtons(
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Ok)
        confirm.setDefaultButton(QMessageBox.StandardButton.Cancel)
        confirm.button(QMessageBox.StandardButton.Ok).setText("Cancel & refund")
        if confirm.exec() != QMessageBox.StandardButton.Ok:
            return

        self._refund_btn.setEnabled(False)
        self._status.setText("Processing your refund…")
        self._worker = authworker.cancel_and_refund(
            self, self._session, self._on_refunded, self._on_refund_failed)
        self._worker.finished.connect(self._release_worker)

    def _on_refunded(self, _result):
        QMessageBox.information(
            self, "Refunded",
            "Your subscription has been cancelled and the payment refunded.\n\n"
            "It usually reaches your card within a few business days. "
            "Thanks for giving Anya a try.")
        self._finish_sign_out()

    def _on_refund_failed(self, message):
        self._refund_btn.setEnabled(True)
        self._status.setText(message)

    def _on_action_failed(self, message):
        self._status.setText(message)

    def _sign_out(self):
        self._finish_sign_out()

    def _sign_out_everywhere(self):
        self._status.setText("Logging out everywhere…")
        self._worker = authworker.revoke_sessions(
            self, self._session,
            lambda _r: self._finish_sign_out(), self._on_action_failed)
        self._worker.finished.connect(self._release_worker)

    def _delete_account(self):
        if DeleteAccountDialog(self).exec() != QDialog.DialogCode.Accepted:
            return
        self._set_deleting(True)
        self._status.setText("Deleting your account…")
        self._worker = authworker.delete_account(
            self, self._session, self._on_deleted, self._on_delete_failed)
        self._worker.finished.connect(self._release_worker)

    def _set_deleting(self, on):
        self._deleting = on
        for btn in self._buttons:
            btn.setEnabled(not on)

    def reject(self):
        # Escape and the title-bar button. Closing mid-deletion would leave the
        # app signed into an account that is about to stop existing.
        if not self._deleting:
            super().reject()

    def _on_deleted(self, result):
        self._set_deleting(False)
        words = "Your Anya account has been deleted."
        note = _STORE_NOTES.get((result or {}).get("storeSubscription"))
        QMessageBox.information(
            self, "Account deleted", f"{words}\n\n{note}" if note else words)
        self._finish_sign_out()

    def _on_delete_failed(self, message):
        self._set_deleting(False)
        self._status.setText(f"Your account was not deleted. {message}")

    def _finish_sign_out(self):
        authstore.clear()
        self.signed_out = True
        self.accept()

    def _release_worker(self):
        # See gate_screen and HighlightReelTab._release_worker: dropping a live
        # QThread's last reference from a slot is fatal, not untidy.
        self._worker = None
