"""Overview, Shots, Form and Accuracy: the pages with a time range."""
from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import RedirectResponse, Response

from .. import insights
from . import Ctx, charts, ctx, queries
from .filters import day, ratio

router = APIRouter()

# (title, column, bucket size, pose metric?, subtitle) for the Form page's bar charts
ANGLE_BUCKETS = [
    ("Make % by launch angle", "launch_angle_deg", 3, False, "45-55° is the usual target"),
    ("Make % by release elbow", "release_elbow_angle", 5, True, "180° = arm fully extended"),
    ("Make % by knee bend", "min_knee_angle", 10, True, "lower = deeper dip"),
]
SHOT_FILTERS = [("all", "All"), ("makes", "Makes"), ("misses", "Misses"),
                ("suspect", "Suspect makes"), ("changed", "Changed by review")]
SHOT_FILTER_NOTES = {
    "suspect": "Makes where the ball left the rim fast or the classifier leans miss: possible rattle-outs "
               "or balls dropping just past the rim. Worth a look.",
    "changed": "Shots where your review disagreed with the tracker.",
}


def time_range(default: str | None = None) -> Callable[..., queries.Range]:
    """Dependency: the page's time range from ?range=30d|90d|365d|all, or ?range=custom&from=&to=."""
    def dep(range: str | None = default, start: str | None = Query(None, alias="from"),  # noqa: A002
            end: str | None = Query(None, alias="to")) -> queries.Range:
        return queries.parse_range(range, start, end)
    return dep


@router.get("/healthz")
def healthz():
    return {"ok": True}


@router.get("/insights")
def old_insights():
    return RedirectResponse("/form")


@router.get("/review/{rest:path}")
def old_review(rest: str):
    return RedirectResponse(f"/{rest}")


# --------------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------------- #
@router.get("/")
def overview(request: Request, rng: queries.Range = Depends(time_range()), c: Ctx = Depends(ctx)):
    with c.db() as conn:
        totals = queries.totals(conn, rng)
        sessions = queries.per_session(conn, rng)
        zones = queries.by_zone(conn, rng)
        distance = queries.by_bucket(conn, rng, f"shot_distance_m / {queries.FT}", 3)

    labels = [day(s["recorded_at"]) for s in sessions]

    def zone_pct(m, a):
        return ratio(m, a) if a >= 3 else None  # a zone needs 3+ shots in a session

    make_pct = charts.responsive(lambda w: charts.line_chart(
        labels, [{"name": "Make %", "values": [ratio(s["makes"], s["attempts"]) for s in sessions]}],
        unit="%", y_min=0, y_max=100, notes=[f"{s['makes']}/{s['attempts']} shots" for s in sessions],
        width=w), charts.FULL)
    zone_trend = charts.responsive(lambda w: charts.line_chart(labels, [
        {"name": "Paint", "values": [zone_pct(s["paint_m"], s["paint_a"]) for s in sessions]},
        {"name": "Mid-range", "values": [zone_pct(s["mid_m"], s["mid_a"]) for s in sessions]},
        {"name": "3-pointers", "values": [zone_pct(s["three_m"], s["three_a"]) for s in sessions]},
    ], unit="%", y_min=0, y_max=100, width=w,
        notes=[f"{s['paint_a']} paint · {s['mid_a']} mid · {s['three_a']} three" for s in sessions],
        empty="No located shots in this range (needs a court calibration)."), charts.FULL)
    consistency = charts.responsive(lambda w: charts.line_chart(labels, [
        {"name": "Launch angle", "values": [s["sd_launch"] for s in sessions]},
        {"name": "Release elbow", "values": [s["sd_elbow"] for s in sessions]},
    ], unit="°", digits=1, y_min=0, width=w), charts.HALF)
    by_distance = charts.responsive(lambda w: charts.bar_chart(
        [f"{d['lo']:.0f}-{d['lo'] + 3:.0f} ft" for d in distance], [ratio(d["makes"], d["attempts"]) for d in distance],
        notes=[f"n={d['attempts']}" for d in distance], width=w, empty="No located shots in this range."), charts.HALF)

    return c.page(request, "overview.html", active="overview", rng=rng, t=totals, zones=zones,
                  recent=list(reversed(sessions))[:5], make_pct=make_pct, zone_trend=zone_trend,
                  consistency=consistency, by_distance=by_distance)


@router.get("/chart.png")
def range_chart(rng: queries.Range = Depends(time_range()), c: Ctx = Depends(ctx)):
    """Shot chart of every located shot in the range."""
    from .. import court

    with c.db() as conn:
        rows = queries.chart_rows(conn, rng)
    if not rows:
        raise HTTPException(404, "no located shots")
    types = [r["court_type"] for r in rows if r["court_type"] in court.COURTS]
    kind = max(set(types), key=types.count) if types else "nba"
    with tempfile.TemporaryDirectory() as d:
        png = court.render_chart(rows, court.COURTS[kind], Path(d) / "chart.png", rng.label).read_bytes()
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=60"})


# --------------------------------------------------------------------------- #
# Shots
# --------------------------------------------------------------------------- #
@router.get("/shots")
def shots(request: Request, show: str = "all", zone: str | None = None,
          rng: queries.Range = Depends(time_range()), c: Ctx = Depends(ctx)):
    show = show if show in queries.SHOT_FILTERS else "all"
    zone = zone if zone in queries.ZONE_ORDER else None
    with c.db() as conn:
        rows = queries.shots(conn, rng, show, zone)
    return c.page(request, "shots.html", active="shots", rng=rng, rows=rows, show=show, zone=zone,
                  filters=SHOT_FILTERS, zones=queries.ZONE_ORDER, note=SHOT_FILTER_NOTES.get(show, ""),
                  limit=queries.SHOTS_LIMIT)


# --------------------------------------------------------------------------- #
# Form
# --------------------------------------------------------------------------- #
@router.get("/form")
def form(request: Request, rng: queries.Range = Depends(time_range()), c: Ctx = Depends(ctx)):
    with c.db() as conn:
        found = queries.form_insights(conn)
        buckets = []
        for title, col, size, pose, sub in ANGLE_BUCKETS:
            rows = queries.by_bucket(conn, rng, col, size, pose=pose)
            chart = charts.responsive(lambda w, rows=rows, size=size: charts.bar_chart(
                [f"{r['lo']:.0f}-{r['lo'] + size:.0f}°" for r in rows], [ratio(r["makes"], r["attempts"]) for r in rows],
                notes=[f"n={r['attempts']}" for r in rows], height=240, width=w), charts.NARROW)
            buckets.append(dict(title=title, sub=sub, chart=chart))
    return c.page(request, "form.html", active="form", rng=rng, found=found, buckets=buckets,
                  n_metrics=len(insights.METRICS))


# --------------------------------------------------------------------------- #
# Accuracy
# --------------------------------------------------------------------------- #
def _total(rows: list[dict], label: str) -> dict:
    keys = ("correct", "paired", "actual", "detected", "false_makes", "false_misses")
    return dict(label=label, **{k: sum(r[k] or 0 for r in rows) for k in keys})


@router.get("/accuracy")
def accuracy(request: Request, rng: queries.Range = Depends(time_range("all")), c: Ctx = Depends(ctx)):
    with c.db() as conn:
        rows = queries.accuracy(conn, rng)
    fresh = [r for r in rows if not r["trained_on"]]
    totals = [_total(rows, "All reviewed")] if rows else []
    if fresh and len(fresh) < len(rows):
        totals.append(_total(fresh, "Not trained on"))
    return c.page(request, "accuracy.html", active="accuracy", rng=rng, rows=rows, totals=totals)
