"""Keeps listening to the chosen app, even if that app closes and opens again."""
import logging
import os
import threading
from typing import Callable

import numpy as np
import psutil

from .capture import App, Capture, app_of

log = logging.getLogger(__name__)
CHECK_EVERY = 2.0
CALL_APPS = ("Discord", "Weixin", "WeChat", "WhatsApp.Root", "WhatsApp", "Zoom", "ms-teams", "Telegram", "QQ", "Skype")


def find_app(name: str) -> App | None:
    for process in psutil.process_iter(["name"]):
        if os.path.splitext(process.info["name"] or "")[0].lower() == name.lower():
            return app_of(process.pid)
    return None


def open_call_app(find=find_app) -> str | None:
    """A call app that is open now. One app alone is much clearer than every sound mixed together."""
    return next((app.name for name in CALL_APPS if (app := find(name))), None)


class Listener:
    """`listen(name)` picks an app, `listen(None)` hears everything, `pause()` hears nothing."""

    def __init__(self, on_audio: Callable[[np.ndarray], None], on_note: Callable[[str], None],
                 capture=Capture, find=find_app):
        self._on_audio, self._on_note, self._make, self._find = on_audio, on_note, capture, find
        self._wanted: tuple[bool, str | None] = (False, None)
        self._current, self._capture, self._said = None, None, None
        self._wake, self._closing = threading.Event(), False
        self._thread = threading.Thread(target=self._run, name="listener", daemon=True)
        self._thread.start()

    def listen(self, name: str | None) -> None:
        self._wanted = (True, name)
        self._wake.set()

    def pause(self) -> None:
        self._wanted = (False, self._wanted[1])
        self._wake.set()

    def close(self) -> None:
        self._closing = True
        self._wake.set()
        self._thread.join(4)

    def _run(self) -> None:
        while not self._closing:
            try:
                self._check()
            except Exception:
                log.exception("Could not check the chosen app")
            self._wake.wait(CHECK_EVERY)
            self._wake.clear()
        self._stop()

    def _stop(self) -> None:
        if self._capture:
            self._capture.stop()
        self._capture = self._current = None

    def _note(self, text: str) -> None:
        if text != self._said:
            self._said = text
            self._on_note(text)

    def _check(self) -> None:
        on, name = self._wanted
        if not on:
            self._stop()
            return self._note("Paused")
        app = self._find(name) if name else None
        if name and not app:
            self._stop()
            return self._note(f"{name} isn't open. Captions start when it is.")
        target = (name, app.pid if app else None)
        if target == self._current:
            return
        self._stop()
        self._current = target
        self._capture = self._make(target[1], self._on_audio, self._failed)
        self._capture.start()
        if self._current == target:
            self._note("Listening. Captions appear when someone speaks.")

    def _failed(self, error: Exception) -> None:
        self._current = None  # the next check tries again
        self._note(f"Can't hear {self._wanted[1] or 'this PC'} right now. Trying again.")
