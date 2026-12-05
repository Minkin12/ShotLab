"""ShotLab web app: dashboard, session reports, shot clips and make/miss review.

  python -m tracker.web [--port 8000]      # http://<host>:8000

Layout
  pages.py      Overview, Shots, Form, Accuracy (+ the range shot chart)
  sessions.py   session list, session page, review API
  media.py      clips and charts from VIDEO_ROOT (Range requests, so phones can play clips)
  queries.py    every database query
  charts.py     SVG chart geometry (drawn by templates/_charts.html)
  templates/    Jinja2 pages; static/ CSS and JavaScript

There's no login: keep it on your LAN or Tailscale.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from ..config import Config
from . import filters, queries
from .refresh import Refresher

HERE = Path(__file__).parent
NAV = [("overview", "/", "Overview"), ("sessions", "/sessions", "Sessions"), ("shots", "/shots", "Shots"),
       ("form", "/form", "Form"), ("accuracy", "/accuracy", "Accuracy")]
RANGED = {"overview", "shots", "form", "accuracy"}  # pages that keep the time range when you switch


@dataclass
class Ctx:
    """What every route needs: settings, templates, the background refresher."""
    cfg: Config
    templates: Jinja2Templates
    refresher: Refresher

    def db(self):
        return queries.connect(self.cfg.database_url)

    def media_url(self, rel: str | None) -> str | None:
        """URL for a file under VIDEO_ROOT (clips/, charts/), or None if it's not there."""
        if not rel:
            return None
        p = self.cfg.video_root / rel
        return f"/media/{rel}?v={int(p.stat().st_mtime)}" if p.exists() else None

    def page(self, request: Request, name: str, **context) -> HTMLResponse:
        return self.templates.TemplateResponse(request, name, context)

    def fragment(self, name: str, **context) -> str:
        """A partial template as a string (sent back to the review page's JavaScript)."""
        return self.templates.get_template(name).render(**context)


def ctx(request: Request) -> Ctx:
    """FastAPI dependency: `c: Ctx = Depends(ctx)`."""
    return request.app.state.ctx


def create_app(cfg: Config | None = None) -> FastAPI:
    from . import media, pages, sessions

    cfg = cfg or Config()
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.filters.update(filters.FILTERS)
    templates.env.globals.update(filters.GLOBALS, NAV=NAV, RANGED=RANGED, RANGES=queries.RANGES,
                                 DEFAULT_RANGE=queries.DEFAULT_RANGE)

    app = FastAPI(title="ShotLab", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.ctx = Ctx(cfg, templates, Refresher(cfg))
    templates.env.globals["media_url"] = app.state.ctx.media_url
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    for module in (pages, sessions, media):
        app.include_router(module.router)
    return app
