"""
account_dialog.py — the signed-in account: plan, renewal, refund, sign out.

Everything money-related that is not the gate. Deliberately a small dialog
rather than a third tab: it is somewhere you go once a year, and a tab would
put billing permanently beside the two things the app is actually for.

Stripe's own hosted billing portal does the heavy lifting for card changes,
invoices and cancel-at-period-end, so the only thing built here is the piece
Stripe has no opinion about: the one-time 14-day full refund.

That button appears only when the server says it should. The server checks the
same conditions again when it is pressed — hiding it is a courtesy to the user,
not the enforcement. See functions/src/callables.ts.

Premium can also be billed through the App Store or Google Play, or come from
a gift code; account_info.summarize() decides what to show for each, and this
dialog lays it out. Gift codes are redeemed here too: redeemGiftCode, then a
token refresh so the new claim is in effect for the next render. `entitlement`
carries that new answer back to app.py after exec().
"""

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout,
)

import account_info
import authstore
import authworker
import firebase_config as cfg
from match_claim import format_date
from theme import (
    SURFACE, TEXT_DIM, WHITE, YELLOW, danger_btn_css, ghost_btn_css, line_edit_css,
)


def _date(unix_seconds):
    return format_date(unix_seconds) or "—"


class AccountDialog(QDialog):
    """`signed_out` is checked by the caller after exec() to know whether to
    drop back to the gate."""

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self._session = session
        self._worker = None
        self._manage_url = None
        self.signed_out = False
        self.entitlement = None     # set when a gift code changed the claim
        self.wants_plans = False    # the user pressed See plans

        self.setWindowTitle("Anya Tennis — Account")
        self.setMinimumWidth(430)
        self._setup_ui()
        self._load()

    def _setup_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(10)

        email = QLabel(self._session.email or "Signed in")
        email.setStyleSheet(f"color: {WHITE}; font-size: 15px; font-weight: 700;")
        lay.addWidget(email)

        self._plan = QLabel("Loading your subscription…")
        self._plan.setWordWrap(True)
        self._plan.setStyleSheet(f"color: {TEXT_DIM}; font-size: 12px;")
        lay.addWidget(self._plan)

        self._free = QLabel("")
        self._free.setWordWrap(True)
        self._free.setVisible(False)
        self._free.setStyleSheet(f"color: {YELLOW}; font-size: 12px;")
        lay.addWidget(self._free)

        lay.addSpacing(8)

        self._plans_btn = QPushButton("SEE PREMIUM PLANS")
        self._plans_btn.setStyleSheet(ghost_btn_css())
        self._plans_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._plans_btn.setFixedHeight(36)
        self._plans_btn.setVisible(False)
        self._plans_btn.clicked.connect(self._see_plans)
        lay.addWidget(self._plans_btn)

        self._portal_btn = QPushButton("MANAGE SUBSCRIPTION")
        self._portal_btn.setStyleSheet(ghost_btn_css())
        self._portal_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._portal_btn.setFixedHeight(36)
        self._portal_btn.setToolTip(
            "Opens Stripe in your browser to change your card, see invoices, "
            "or cancel at the end of the period.")
        self._portal_btn.clicked.connect(self._manage)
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

        # ── Gift code ──
        gift_lbl = QLabel("REDEEM A GIFT CODE")
        gift_lbl.setStyleSheet(f"color: {TEXT_DIM}; font-size: 11px; font-weight: 700;")
        lay.addWidget(gift_lbl)
        gift_row = QHBoxLayout()
        self._gift_edit = QLineEdit()
        self._gift_edit.setStyleSheet(line_edit_css())
        self._gift_edit.setPlaceholderText("ANYA-XXXX-XXXX-XXXX")
        self._gift_edit.returnPressed.connect(self._redeem)
        gift_row.addWidget(self._gift_edit, 1)
        self._gift_btn = QPushButton("REDEEM")
        self._gift_btn.setStyleSheet(ghost_btn_css())
        self._gift_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._gift_btn.clicked.connect(self._redeem)
        gift_row.addWidget(self._gift_btn)
        lay.addLayout(gift_row)

        lay.addSpacing(6)

        row = QHBoxLayout()
        signout = QPushButton("SIGN OUT")
        signout.setStyleSheet(ghost_btn_css())
        signout.setCursor(Qt.CursorShape.PointingHandCursor)
        signout.clicked.connect(self._sign_out)
        row.addWidget(signout)

        everywhere = QPushButton("SIGN OUT EVERYWHERE")
        everywhere.setStyleSheet(ghost_btn_css())
        everywhere.setCursor(Qt.CursorShape.PointingHandCursor)
        everywhere.setToolTip(
            "Signs you out on every computer. Use this if you think someone "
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

        self._status = QLabel("")
        self._status.setWordWrap(True)
        self._status.setStyleSheet(f"color: {TEXT_DIM}; font-size: 11px;")
        lay.addWidget(self._status)

        self.setStyleSheet(f"QDialog {{ background: {SURFACE}; }}")

    # ── Loading ────────────────────────────────────────────────────────────

    def _load(self):
        self._worker = authworker.fetch_account(
            self, self._session, self._on_loaded, self._on_failed)
        self._worker.finished.connect(self._release_worker)

    def _on_loaded(self, info):
        summary = account_info.summarize(info)
        self._plan.setText(summary.plan_line)
        self._free.setText(summary.free_line)
        self._free.setVisible(bool(summary.free_line))
        self._plans_btn.setVisible(summary.show_plans)

        # Stores and Stripe never share a button: a store subscription is
        # managed in the store, and the Stripe portal would show nothing.
        self._portal_btn.setVisible(summary.manage is not None)
        self._portal_btn.setText(summary.manage_label)
        self._manage_url = summary.manage_url if summary.manage == "url" else None
        if self._manage_url:
            self._portal_btn.setToolTip(
                "Opens your subscriptions in your browser. Premium bought on a "
                "phone is changed or cancelled there.")

        self._refund_btn.setVisible(False)
        self._refund_note.setVisible(False)
        if not summary.refund_allowed:
            return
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

    def _manage(self):
        if self._manage_url:
            QDesktopServices.openUrl(QUrl(self._manage_url))
            return
        self._open_portal()

    def _see_plans(self):
        self.wants_plans = True
        self.accept()

    def _redeem(self):
        code = "".join(self._gift_edit.text().split()).upper()
        if not code:
            self._status.setText("Enter the code from your gift card.")
            return
        if self._worker is not None:
            self._status.setText("One moment — still loading your account.")
            return
        self._gift_btn.setEnabled(False)
        self._status.setText("Redeeming your gift…")
        self._worker = authworker.redeem_gift_code(
            self, self._session, code, self._on_redeemed, self._on_redeem_failed)
        self._worker.finished.connect(self._release_worker)

    def _on_redeemed(self, result, entitlement):
        self._gift_btn.setEnabled(True)
        self._gift_edit.clear()
        self.entitlement = entitlement
        months = (result or {}).get("months")
        until = _date((result or {}).get("until"))
        what = f"{months} months of Premium" if months else "Premium"
        self._status.setText(f"Gift redeemed: {what}, through {until}. Enjoy!")
        # The worker slot is released on `finished`; reload once it has been.
        self._reload_after_worker = True

    def _on_redeem_failed(self, message):
        self._gift_btn.setEnabled(True)
        self._status.setText(message)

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
        self._status.setText("Signing out everywhere…")
        self._worker = authworker.revoke_sessions(
            self, self._session,
            lambda _r: self._finish_sign_out(), self._on_action_failed)
        self._worker.finished.connect(self._release_worker)

    def _finish_sign_out(self):
        authstore.clear()
        self.signed_out = True
        self.accept()

    def _release_worker(self):
        # See gate_screen and HighlightReelTab._release_worker: dropping a live
        # QThread's last reference from a slot is fatal, not untidy.
        self._worker = None
        if getattr(self, "_reload_after_worker", False):
            self._reload_after_worker = False
            self._load()
