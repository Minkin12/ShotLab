"""Session list, session page (report + shot review) and the review API.

Review flow: each tap saves the label (debug/<video>_review.json) and the shot's
truth_made, so charts follow at once. When every shot is labelled, the truth file is
written and the session scored, the same as `tracker eval`. Insights and charts are
refreshed in the background.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse

from .. import report, review
from ..insights import BY_COLUMN
from . import Ctx, charts, ctx, queries
from .filters import feet, num
from .filters import stem as stem_of

log = logging.getLogger(__name__)
router = APIRouter()
LABEL_BUTTONS = [("make", "Make"), ("miss", "Miss"), ("none", "Not a shot")]
REVIEW_FILTERS = [("all", "All"), ("todo", "To review"), ("make", "Tracker: make"), ("miss", "Tracker: miss"),
                  ("changed", "Changed")]


# --------------------------------------------------------------------------- #
# Loading a session
# --------------------------------------------------------------------------- #
class Loaded:
    """One session with its shots and review state."""

    def __init__(self, c: Ctx, conn, sid: int):
        self.session = queries.session(conn, sid)
        if self.session is None:
            raise HTTPException(404, "no such session")
        self.id = sid
        self.rows = queries.session_shots(conn, sid)
        self.stem = stem_of(self.session["video_file"])
        self.state = review.load(c.cfg.debug, self.stem, self.rows)

    def row(self, n: int) -> dict:
        r = next((r for r in self.rows if r["shot_number"] == n), None)
        if r is None:
            raise HTTPException(404, "no such shot")
        return r


def shot_info(r: dict) -> str:
    """'right wing 3 · 22 ft · arc 49° · p(make) 0.93'"""
    parts = [r["zone"]] if r.get("zone") else []
    if r.get("shot_distance_m") is not None:
        parts.append(feet(r["shot_distance_m"]))
    if r.get("launch_angle_deg") is not None:
        parts.append(f"arc {num(r['launch_angle_deg'], 0, '°')}")
    if r.get("make_prob") is not None:
        parts.append(f"p(make) {r['make_prob']:.2f}")
    return " · ".join(parts)


def report_context(c: Ctx, conn, s: Loaded) -> dict:
    rep = report.build(s.rows, bool(s.session["reviewed"]), queries.other_sessions(conn, s.id))
    per_shot = rep["per_shot"]
    shot_chart = charts.responsive(lambda w: charts.line_chart(
        [f"#{p['n']}" for p in per_shot],
        [{"name": "Knee bend", "values": [p["knee"] for p in per_shot]},
         {"name": "Release elbow", "values": [p["elbow"] for p in per_shot]},
         {"name": "Launch angle", "values": [p["launch"] for p in per_shot]}],
        unit="°", notes=[p["result"] for p in per_shot], height=220, width=w), charts.FULL)
    return dict(rep=rep, chart=c.media_url(f"charts/{s.stem}.png"), shot_chart=shot_chart,
                drift=[BY_COLUMN[col] for col in report.DRIFT_METRICS])


def review_context(s: Loaded) -> dict:
    done, total = s.state.progress(s.rows)
    return dict(s=s.session, done=done, total=total, added=sorted(s.state.added, key=lambda a: a["t"]))


def status(c: Ctx, conn, sid: int) -> dict:
    """The review page's state after a change, with the parts of the page to replace."""
    s = Loaded(c, conn, sid)
    rc = review_context(s)
    return {
        "labels": {str(r["shot_number"]): s.state.label(r) for r in s.rows},
        "done": rc["done"], "total": rc["total"], "complete": rc["done"] == rc["total"],
        "score_html": c.fragment("_score.html", **rc),
        "added_html": c.fragment("_added.html", **rc),
        "report_html": c.fragment("_report.html", **report_context(c, conn, s)),
    }


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
@router.get("/sessions")
def session_list(request: Request, c: Ctx = Depends(ctx)):
    with c.db() as conn:
        sessions = queries.sessions(conn)
    in_progress = {s["id"] for s in sessions if review.state_path(c.cfg.debug, stem_of(s["video_file"])).exists()}
    return c.page(request, "sessions.html", active="sessions", sessions=sessions, in_progress=in_progress,
                  all_chart=c.media_url("charts/all.png"))


@router.get("/sessions/{sid}")
def session_page(request: Request, sid: int, c: Ctx = Depends(ctx)):
    with c.db() as conn:
        s = Loaded(c, conn, sid)
        report_ctx = report_context(c, conn, s)
    shots = []
    for r in s.rows:
        label = s.state.label(r)
        called = "make" if r["made"] else "miss"
        shots.append(dict(row=r, label=label, called=called, changed=label is not None and label != called,
                          clip=c.media_url(r.get("clip_path")), info=shot_info(r)))
    return c.page(request, "session.html", active="sessions", stem=s.stem, shots=shots, state=s.state,
                  buttons=LABEL_BUTTONS, review_filters=REVIEW_FILTERS, api=f"/api/sessions/{sid}",
                  **review_context(s), **report_ctx)


@router.get("/shots/{shot_id}")
def shot_link(shot_id: int, c: Ctx = Depends(ctx)):
    """Jump to one shot on its session page."""
    with c.db() as conn:
        r = queries.shot_location(conn, shot_id)
    if r is None:
        raise HTTPException(404, "no such shot (the session may have been re-processed)")
    return RedirectResponse(f"/sessions/{r['session_id']}#shot-{r['shot_number']}")


# --------------------------------------------------------------------------- #
# Review API
# --------------------------------------------------------------------------- #
def _save(c: Ctx, conn, s: Loaded, changed: list[dict]) -> dict:
    review.save(c.cfg.debug, s.stem, s.state)
    for r in changed:  # charts and stats follow the review straight away
        label = s.state.label(r)
        queries.set_truth(conn, r["id"], None if label in (None, "none") else label == "make")
    conn.commit()
    if s.state.complete(s.rows):
        review.write_truth(c.cfg.debug, s.stem, s.state, s.rows)
        from ..evaluate import Settings, run

        try:
            run(c.cfg, Settings.from_config(c.cfg), only=[s.stem], insights=False)
        except Exception as e:  # noqa: BLE001
            log.warning("scoring %s failed: %s", s.stem, e)
    c.refresher.request(s.stem)
    return status(c, conn, s.id)


@router.post("/api/sessions/{sid}/shots/{n}")
def label_shot(sid: int, n: int, payload: dict = Body(...), c: Ctx = Depends(ctx)):
    label = payload.get("label")
    if label not in review.LABELS:
        raise HTTPException(400, f"label must be one of {review.LABELS}")
    with review.lock, c.db() as conn:
        s = Loaded(c, conn, sid)
        row = s.row(n)
        s.state.set(row, label)
        return _save(c, conn, s, [row])


@router.post("/api/sessions/{sid}/accept")
def accept_rest(sid: int, c: Ctx = Depends(ctx)):
    """Label every unlabelled shot as the tracker called it."""
    with review.lock, c.db() as conn:
        s = Loaded(c, conn, sid)
        todo = [r for r in s.rows if s.state.label(r) is None]
        for r in todo:
            s.state.set(r, "make" if r["made"] else "miss")
        return _save(c, conn, s, todo)


@router.post("/api/sessions/{sid}/missed")
def add_missed(sid: int, payload: dict = Body(...), c: Ctx = Depends(ctx)):
    """A shot the tracker didn't see, by its time in the video."""
    try:
        t = review.parse_clock(str(payload.get("time", "")))
    except ValueError:
        raise HTTPException(400, "time must look like 3:41 or 221.5") from None
    with review.lock, c.db() as conn:
        s = Loaded(c, conn, sid)
        length = s.session["duration_s"]
        if length and not 0 <= t <= length:
            raise HTTPException(400, f"time must be within the video (0:00-{int(length // 60)}:{int(length % 60):02d})")
        s.state.added = [a for a in s.state.added if abs(a["t"] - t) > 0.5]
        s.state.added.append({"t": round(t, 2), "made": bool(payload.get("made"))})
        return _save(c, conn, s, [])


@router.post("/api/sessions/{sid}/missed/delete")
def delete_missed(sid: int, payload: dict = Body(...), c: Ctx = Depends(ctx)):
    t = float(payload.get("t", -1))
    with review.lock, c.db() as conn:
        s = Loaded(c, conn, sid)
        s.state.added = [a for a in s.state.added if abs(a["t"] - t) > 0.01]
        return _save(c, conn, s, [])
