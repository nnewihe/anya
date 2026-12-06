"""
match_gate.py — the Qt side of match_claim: one claim before a render.

app.py owns one MatchGate and keeps it told about the current entitlement
state and session; both tabs hold a reference and call request() from their
Build / Render button. The tab disables its button, the claim runs on a
worker thread, and exactly one of the two callbacks fires on the GUI thread.

A refused free match also gets a dialog with Subscribe, which emits
`subscribe_requested`; app.py answers that by showing the pricing page.
"""

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QMessageBox

import authworker
import firebase_config as cfg
import match_claim
from applog import logger
from entitlement import EntState


class MatchGate(QObject):
    subscribe_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.state = EntState.SIGNED_OUT
        self.session = None
        self._worker = None

    def update(self, state, session):
        self.state = state
        self.session = session

    @property
    def busy(self):
        return self._worker is not None

    def request(self, widget, video_path, on_allowed, on_refused):
        """Claim the match for `video_path`, then call on_allowed() or
        on_refused(message). `widget` parents the dialog."""
        if self._worker is not None:
            on_refused("Already checking — one moment.")
            return
        match_id = match_claim.match_id_for(video_path)

        def _done(outcome):
            logger().info("match claim: %r", outcome)
            if outcome.allowed:
                on_allowed()
                return
            on_refused(outcome.message)
            if outcome.kind == match_claim.Outcome.REFUSED:
                self._offer_subscribe(widget, outcome)

        self._worker = authworker.claim_match(
            self, self.state, self.session, match_id, _done, on_refused)
        self._worker.finished.connect(self._release_worker)

    def _offer_subscribe(self, widget, outcome):
        box = QMessageBox(widget)
        box.setWindowTitle("Anya Premium")
        box.setText(outcome.message)
        box.setInformativeText(
            f"Premium makes unlimited reels. New subscribers get "
            f"{cfg.TRIAL_DAYS} days free.")
        subscribe = box.addButton("Subscribe", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Not now", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(subscribe)
        box.exec()
        if box.clickedButton() is subscribe:
            self.subscribe_requested.emit()

    def _release_worker(self):
        # See authworker's docstring: drop the QThread on `finished` only.
        self._worker = None
