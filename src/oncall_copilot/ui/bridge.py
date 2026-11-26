"""pywebview shell: opens the always-on-top panel and pushes views to it.

Calls in go through ``js_api`` (``PanelApi``); views go out with ``evaluate_js``.
``webview.start()`` owns the main thread, so all app work runs on other threads.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Callable

from oncall_copilot.ui.model import PanelModel

_log = logging.getLogger(__name__)
WEB_DIR = Path(__file__).resolve().parent / "web"
HEIGHT_MARGIN = 48  # leave room for the taskbar


class PanelApi:
    """The only object exposed to JavaScript. Underscore names are hidden by pywebview."""

    def __init__(self, start_call: Callable[[str], None], end_call: Callable[[], None],
                 toggle_drawer: Callable[[], None], help_now: Callable[[], None],
                 think_deeper: Callable[[], None], mark_asked: Callable[[str], None],
                 copy: Callable[[str], bool], open_call_folder: Callable[[], None],
                 generate_report: Callable[[], None], dismiss_post_call: Callable[[], None]):
        self._start_call = start_call
        self._end_call = end_call
        self._toggle_drawer = toggle_drawer
        self._help_now = help_now
        self._think_deeper = think_deeper
        self._mark_asked = mark_asked
        self._copy = copy
        self._open_call_folder = open_call_folder
        self._generate_report = generate_report
        self._dismiss_post_call = dismiss_post_call

    def start_call(self, ticket_context: str = "") -> None:
        self._start_call(ticket_context or "")

    def end_call(self) -> None:
        self._end_call()

    def toggle_drawer(self) -> None:
        self._toggle_drawer()

    def help_now(self) -> None:
        self._help_now()

    def think_deeper(self) -> None:
        self._think_deeper()

    def mark_asked(self, text: str) -> None:
        self._mark_asked(text or "")

    def copy(self, kind: str) -> bool:
        return bool(self._copy(kind))

    def open_call_folder(self) -> None:
        self._open_call_folder()

    def generate_report(self) -> None:
        self._generate_report()

    def dismiss_post_call(self) -> None:
        self._dismiss_post_call()


class Bridge:
    def __init__(self, model: PanelModel, api: object, *, width: int = 380,
                 always_on_top: bool = True):
        self.model = model
        self.api = api
        self.width = width
        self.always_on_top = always_on_top
        self._window = None
        self._loaded = False
        self._push_lock = threading.Lock()
        model.subscribe(self.push)

    def attach(self, window) -> None:
        """Bind a window (anything with ``evaluate_js``) and push the current view."""
        self._window = window
        self._loaded = True
        self.push()

    def detach(self) -> None:
        """The window is gone: further pushes are no-ops."""
        with self._push_lock:
            self._loaded = False
            self._window = None

    def push(self) -> None:
        if not self._loaded or self._window is None:
            return
        with self._push_lock:
            try:
                js = f"window.render({json.dumps(self.model.to_view())})"
                self._window.evaluate_js(js)
            except Exception:
                _log.warning("could not push view (window closed?)", exc_info=True)

    def run(self, on_started: Callable[[], None] | None = None,
            on_closed: Callable[[], None] | None = None) -> None:
        """Open the window and block until it is closed (must be the main thread)."""
        import webview

        x, y, height = 0, 0, 720
        try:
            scr = next((s for s in webview.screens if s.x == 0 and s.y == 0), webview.screens[0])
            x, y = scr.x + scr.width - self.width, scr.y
            height = scr.height - HEIGHT_MARGIN
        except Exception:
            _log.warning("could not read screen size; using defaults", exc_info=True)
        window = webview.create_window(
            "OnCall Copilot", url=str(WEB_DIR / "index.html"), js_api=self.api,
            width=self.width, height=height, x=x, y=y, on_top=self.always_on_top,
            resizable=False, background_color="#14171c")
        window.events.loaded += lambda: self.attach(window)
        def closed() -> None:
            self.detach()
            if on_closed is not None:
                on_closed()

        window.events.closed += closed
        webview.start(on_started)
