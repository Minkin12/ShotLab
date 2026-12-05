"""Per-session report: the numbers behind the review app's session page.

Pure functions over shot rows (dicts as stored in the shots table), so they're easy
to test. A shot's result is the reviewed one where there is one (truth_made), else the
tracker's. In a reviewed session, detections the review marked "not a shot" are left out.
"""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field

from .court import ZONES
from .insights import BY_COLUMN, METRICS, MIN_FORM_CONFIDENCE

DRIFT_METRICS = ["release_elbow_angle", "min_knee_angle", "launch_angle_deg", "release_speed_mps"]
UNUSUAL_Z = 1.5  # session mean this many SDs from your usual session = worth a look
MIN_OTHER_SESSIONS = 3


def result(r: dict) -> bool:
    return bool(r["truth_made"]) if r.get("truth_made") is not None else bool(r["made"])


def counted(rows: list[dict], reviewed: bool) -> list[dict]:
    """Shots that count: in a reviewed session, only those the review paired with a real shot."""
    return [r for r in rows if not reviewed or r.get("truth_made") is not None]


def pct(m: int, a: int) -> float | None:
    return 100.0 * m / a if a else None


@dataclass
class Split:
    label: str
    makes: int
    attempts: int
    means: dict[str, float | None] = field(default_factory=dict)

    @property
    def pct(self) -> float | None:
        return pct(self.makes, self.attempts)


def _metric_ok(r: dict, col: str) -> bool:
    v = r.get(col)
    if v is None or not math.isfinite(float(v)):
        return False
    m = BY_COLUMN[col]
    return not m.form or (r.get("form_confidence") or 0) >= MIN_FORM_CONFIDENCE


def mean_of(rows: list[dict], col: str) -> float | None:
    vals = [float(r[col]) for r in rows if _metric_ok(r, col)]
    return statistics.fmean(vals) if vals else None


def summary(rows: list[dict]) -> dict:
    makes = sum(result(r) for r in rows)
    twos = [r for r in rows if r.get("is_three") is False]
    threes = [r for r in rows if r.get("is_three") is True]
    return dict(
        attempts=len(rows), makes=makes, pct=pct(makes, len(rows)),
        twos=(sum(result(r) for r in twos), len(twos)), threes=(sum(result(r) for r in threes), len(threes)),
        located=sum(r.get("zone") is not None for r in rows),
    )


def streaks(rows: list[dict]) -> dict:
    best = {True: 0, False: 0}
    run, last = 0, None
    for r in rows:
        y = result(r)
        run = run + 1 if y == last else 1
        last = y
        best[y] = max(best[y], run)
    return dict(makes=best[True], misses=best[False])


def thirds(rows: list[dict]) -> list[Split]:
    """The session in three parts by shot order: does it fall off as you tire?"""
    n = len(rows)
    if n < 6:
        return []
    out = []
    for k, label in enumerate(("First third", "Middle third", "Last third")):
        part = rows[round(k * n / 3): round((k + 1) * n / 3)]
        out.append(Split(label, sum(result(r) for r in part), len(part),
                         {c: mean_of(part, c) for c in DRIFT_METRICS}))
    return out


def zones(rows: list[dict], others: list[dict]) -> list[dict]:
    """Per zone: this session vs every other session."""
    out = []
    for z in ZONES:
        here = [r for r in rows if r.get("zone") == z]
        before = [r for r in others if r.get("zone") == z]
        if not here:
            continue
        m, a = sum(result(r) for r in here), len(here)
        bm, ba = sum(result(r) for r in before), len(before)
        p, bp = pct(m, a), pct(bm, ba)
        out.append(dict(zone=z, makes=m, attempts=a, pct=p, usual_makes=bm, usual_attempts=ba, usual_pct=bp,
                        diff=None if bp is None else p - bp))
    return out


def vs_usual(rows: list[dict], other_sessions: list[list[dict]]) -> list[dict]:
    """This session's average for each metric against your other sessions' averages.
    Camera position shifts the measured angles a little, so only big gaps are flagged."""
    out = []
    pcts = [pct(sum(result(r) for r in s), len(s)) for s in other_sessions if s]
    cols = [("make_pct", "Make %", "%", 0)] + [(m.column, m.label, m.unit, m.digits) for m in METRICS]
    for col, label, unit, digits in cols:
        if col == "make_pct":
            this = pct(sum(result(r) for r in rows), len(rows)) if rows else None
            usual = [p for p in pcts if p is not None]
        else:
            this = mean_of(rows, col)
            usual = [v for s in other_sessions if (v := mean_of(s, col)) is not None]
        if this is None:
            continue
        mu = statistics.fmean(usual) if usual else None
        sd = statistics.stdev(usual) if len(usual) >= 2 else None
        z = (this - mu) / sd if sd else None
        flag = z is not None and len(usual) >= MIN_OTHER_SESSIONS and abs(z) >= UNUSUAL_Z
        out.append(dict(metric=col, label=label, unit=unit.strip(), digits=digits, value=this, usual=mu,
                        usual_sd=sd, sessions=len(usual), z=z, unusual=flag))
    return out


def build(rows: list[dict], reviewed: bool, others_by_session: dict[int, tuple[bool, list[dict]]]) -> dict:
    """Everything the session page shows. others_by_session: {session id: (reviewed, rows)}
    for every other session."""
    shots = counted(sorted(rows, key=lambda r: r["shot_number"]), reviewed)
    others = [counted(rs, rv) for rv, rs in others_by_session.values()]
    flat = [r for s in others for r in s]
    return dict(
        summary=summary(shots), streaks=streaks(shots), thirds=thirds(shots),
        zones=zones(shots, flat), vs_usual=vs_usual(shots, others),
        usual_pct=pct(sum(result(r) for r in flat), len(flat)),
        per_shot=[dict(n=r["shot_number"], result="make" if result(r) else "miss",
                       knee=float(r["min_knee_angle"]) if _metric_ok(r, "min_knee_angle") else None,
                       elbow=float(r["release_elbow_angle"]) if _metric_ok(r, "release_elbow_angle") else None,
                       launch=float(r["launch_angle_deg"]) if _metric_ok(r, "launch_angle_deg") else None)
                  for r in shots],
    )
