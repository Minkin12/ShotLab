"""Background refresh after reviews: form insights and shot charts, debounced so a burst
of taps triggers one refresh a few seconds after the last."""
from __future__ import annotations

import logging
import threading
import time

from .. import insights
from ..config import Config

log = logging.getLogger(__name__)


class Refresher:
    def __init__(self, cfg: Config, delay: float = 3.0):
        self.cfg, self.delay = cfg, delay
        self._due: float | None = None
        self._stems: set[str] = set()
        self._cv = threading.Condition()
        self._thread: threading.Thread | None = None

    def request(self, stem: str) -> None:
        """Refresh soon; the session's own chart and the all-sessions one are redrawn."""
        with self._cv:
            self._due = time.monotonic() + self.delay
            self._stems.add(stem)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()
            self._cv.notify()

    def _run(self) -> None:
        while True:
            with self._cv:
                while self._due is None:
                    if not self._cv.wait(timeout=60):  # idle for a minute: let the thread end
                        self._thread = None
                        return
                wait = self._due - time.monotonic()
                if wait > 0:
                    self._cv.wait(timeout=wait)
                    continue
                stems, self._stems, self._due = self._stems, set(), None
            self.refresh(stems)

    def refresh(self, stems: set[str]) -> None:
        insights.refresh_quietly(self.cfg.database_url)
        try:
            from ..courtcli import render_from_db

            for stem in stems:
                render_from_db(self.cfg, [stem], title=stem)
            render_from_db(self.cfg, title="All sessions")
        except Exception as e:  # noqa: BLE001 - a chart is never worth an error
            log.warning("chart refresh failed: %s", e)
