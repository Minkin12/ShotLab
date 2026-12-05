"""Form on makes vs misses, with a significance test.

  python -m tracker.main insights          # recompute, save to the form_insights table, print

For each form and arc metric this asks: is it different on makes than on misses,
by more than chance would give?

Two things would fool a naive makes-vs-misses comparison, so shots are only ever
compared with shots from the same session at a similar distance:
  * the camera moves between sessions, which shifts the measured 2D angles, and
  * close shots go in more often and are shot differently (less jump, flatter).
Each value is taken relative to the average of its group (session x distance band),
and the p-value comes from a permutation test that shuffles make/miss only within
those groups. p-values are then Holm-corrected for testing many metrics at once.

A difference is called consistent only if it also holds in most single sessions,
so one odd session can't create a finding on its own.
"""
from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Metric:
    column: str
    label: str
    unit: str
    higher: str  # how to say "higher" for this metric
    lower: str
    form: bool  # pose metric: needs form_confidence
    digits: int = 1


METRICS = [
    Metric("release_elbow_angle", "Elbow at release", "°", "straighter", "more bent", True),
    Metric("set_point_elbow_angle", "Elbow at set point", "°", "more open", "tighter", True),
    Metric("min_knee_angle", "Knee bend", "°", "shallower", "deeper", True),
    Metric("dip_to_release_ms", "Dip to release time", " ms", "slower", "quicker", True, 0),
    Metric("release_height_ratio", "Release height (wrist / head)", "", "higher", "lower", True, 2),
    Metric("torso_lean_deg", "Torso lean", "°", "more forward", "more fading back", True),
    Metric("jump_ratio", "Jump", "", "higher", "lower", True, 2),
    Metric("launch_angle_deg", "Launch angle", "°", "higher", "flatter", False),
    Metric("entry_angle_deg", "Entry angle", "°", "steeper", "flatter", False),
    Metric("release_speed_mps", "Release speed", " m/s", "faster", "slower", False, 2),
    Metric("apex_above_rim_m", "Arc height above rim", " m", "higher", "lower", False, 2),
]
BY_COLUMN = {m.column: m for m in METRICS}

MIN_FORM_CONFIDENCE = 0.5
MIN_SHOTS = 8  # makes and misses each, before testing at all
ALPHA = 0.05
AGREE_FRAC = 0.6  # share of sessions that must show the same direction
DISTANCE_BANDS = (3.0, 5.5)  # m: close / mid / long (unlocated shots form their own band)

VERDICTS = {
    "consistent": "Real difference",
    "unsteady": "Significant overall, but not in most sessions yet",
    "maybe": "Possible - could still be chance",
    "none": "No clear difference",
    "too_few": "Not enough shots yet",
}


@dataclass
class Insight:
    metric: str
    label: str
    unit: str
    n_makes: int
    n_misses: int
    make_mean: float | None
    miss_mean: float | None
    diff: float | None  # makes minus misses, like-for-like (same session and distance)
    effect_size: float | None  # Cohen's d on the like-for-like values
    p_value: float | None
    p_holm: float | None
    sessions_agree: int
    sessions_compared: int
    verdict: str
    summary: str

    @property
    def verdict_text(self) -> str:
        return VERDICTS[self.verdict]


def band(distance: float | None) -> int:
    if distance is None or (isinstance(distance, float) and math.isnan(distance)):
        return -1
    return sum(distance >= b for b in DISTANCE_BANDS)


def _usable(rows: list[dict], m: Metric) -> list[dict]:
    out = []
    for r in rows:
        v = r.get(m.column)
        if v is None or r.get("made") is None or not math.isfinite(float(v)):
            continue
        if m.form and (r.get("form_confidence") or 0) < MIN_FORM_CONFIDENCE:
            continue
        out.append(r)
    return out


def _blocks(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For values sorted by group: (start index of each block, group number of each value)."""
    _, gid = np.unique(groups, return_inverse=True)
    starts = np.flatnonzero(np.r_[True, gid[1:] != gid[:-1]])
    return starts, gid


def group_diff(values: np.ndarray, made: np.ndarray, groups: np.ndarray) -> float:
    """Make-minus-miss difference within each group, averaged over the groups with
    weight n_make*n_miss/n (the most informative groups count most)."""
    order = np.argsort(groups, kind="stable")
    v, y = values[order], made[order].astype(bool)
    starts, _ = _blocks(groups[order])
    n_g = np.diff(np.r_[starts, len(v)])
    mk = np.add.reduceat(y.astype(int), starts)
    s_mk = np.add.reduceat(np.where(y, v, 0.0), starts)
    tot = np.add.reduceat(v, starts)
    ok = (mk > 0) & (mk < n_g)
    w = np.where(ok, mk * (n_g - mk) / n_g, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(ok, s_mk / mk - (tot - s_mk) / (n_g - mk), 0.0)
    return float((w * d).sum() / w.sum()) if w.sum() > 0 else 0.0


def permutation_p(values: np.ndarray, made: np.ndarray, groups: np.ndarray, n_perm: int = 4000,
                  seed: int = 0) -> tuple[float, float]:
    """(observed difference, two-sided p) for `group_diff`, shuffling the make/miss
    labels only within each group."""
    order = np.argsort(groups, kind="stable")
    v, y = values[order], made[order].astype(bool)
    starts, gid = _blocks(groups[order])
    n_g = np.diff(np.r_[starts, len(v)])
    mk = np.add.reduceat(y.astype(int), starts)
    tot = np.add.reduceat(v, starts)
    ok = (mk > 0) & (mk < n_g)
    w = np.where(ok, mk * (n_g - mk) / n_g, 0.0)
    w = w / w.sum()
    safe_mk, safe_ms = np.maximum(mk, 1), np.maximum(n_g - mk, 1)
    obs = group_diff(values, made, groups)
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    while done < n_perm:
        k = min(500, n_perm - done)
        keys = rng.random((k, len(v))) + gid[None, :]  # sorting keeps each group in its own block
        perm_y = y[np.argsort(keys, axis=1)]
        s_mk = np.add.reduceat(np.where(perm_y, v[None, :], 0.0), starts, axis=1)
        d = ((s_mk / safe_mk - (tot - s_mk) / safe_ms) * w).sum(axis=1)
        hits += int((np.abs(d) >= abs(obs) - 1e-12).sum())
        done += k
    return obs, (hits + 1) / (n_perm + 1)


def holm(pvalues: list[float | None]) -> list[float | None]:
    idx = sorted((p, i) for i, p in enumerate(pvalues) if p is not None)
    out: list[float | None] = [None] * len(pvalues)
    running = 0.0
    m = len(idx)
    for rank, (p, i) in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * p))
        out[i] = running
    return out


def _fmt(m: Metric, v: float) -> str:
    return f"{abs(v):.{m.digits}f}{m.unit}"


def analyse_metric(rows: list[dict], m: Metric, n_perm: int = 4000) -> Insight:
    use = _usable(rows, m)
    makes = [r for r in use if r["made"]]
    misses = [r for r in use if not r["made"]]
    base = dict(metric=m.column, label=m.label, unit=m.unit.strip(), n_makes=len(makes), n_misses=len(misses),
                make_mean=float(np.mean([r[m.column] for r in makes])) if makes else None,
                miss_mean=float(np.mean([r[m.column] for r in misses])) if misses else None)

    # like-for-like groups: same session, same distance band; only groups with both outcomes count
    groups: dict[tuple, list[dict]] = {}
    for r in use:
        groups.setdefault((r["session_id"], band(r.get("shot_distance_m"))), []).append(r)
    kept = [g for g in groups.values() if any(r["made"] for r in g) and not all(r["made"] for r in g)]
    vals, made, gids, sess = [], [], [], []
    for gi, g in enumerate(kept):
        mu = float(np.mean([r[m.column] for r in g]))
        for r in g:
            vals.append(float(r[m.column]) - mu)
            made.append(bool(r["made"]))
            gids.append(gi)
            sess.append(r["session_id"])
    vals_a, made_a = np.array(vals), np.array(made, dtype=bool)
    n_mk, n_ms = int(made_a.sum()), int((~made_a).sum())
    if n_mk < MIN_SHOTS or n_ms < MIN_SHOTS:
        return Insight(**base, diff=None, effect_size=None, p_value=None, p_holm=None, sessions_agree=0,
                       sessions_compared=0, verdict="too_few",
                       summary="Not measured on any shots yet" if not use else
                       f"Needs {MIN_SHOTS}+ comparable makes and misses (have {n_mk} and {n_ms})")

    gids_a, sess_a = np.array(gids), np.array(sess)
    diff, p = permutation_p(vals_a, made_a, gids_a, n_perm)
    # effect size: the difference over the spread of shots around their own group and outcome
    resid = vals_a.copy()
    for key in set(zip(gids, made)):
        mask = (gids_a == key[0]) & (made_a == key[1])
        resid[mask] -= resid[mask].mean()
    sd = math.sqrt((resid ** 2).sum() / max(1, len(resid) - 2 * len(kept)))
    d = diff / sd if sd > 0 else 0.0

    agree = compared = 0
    for s in np.unique(sess_a):
        mask = sess_a == s
        if made_a[mask].sum() >= 2 and (~made_a[mask]).sum() >= 2:
            compared += 1
            agree += group_diff(vals_a[mask], made_a[mask], gids_a[mask]) * diff > 0
    word = m.higher if diff > 0 else m.lower
    summary = f"On makes: {_fmt(m, diff)} {word} than on misses"
    return Insight(**base, diff=float(diff), effect_size=float(d), p_value=float(p), p_holm=None,
                   sessions_agree=agree, sessions_compared=compared, verdict="none", summary=summary)


def _verdict(i: Insight) -> str:
    if i.p_value is None:
        return "too_few"
    if i.p_holm is not None and i.p_holm < ALPHA:
        ok = i.sessions_compared >= 2 and i.sessions_agree >= math.ceil(AGREE_FRAC * i.sessions_compared)
        return "consistent" if ok else "unsteady"
    return "maybe" if i.p_value < ALPHA else "none"


def analyse(rows: list[dict], n_perm: int = 4000) -> list[Insight]:
    """rows: one dict per shot with session_id, made (the reviewed result where there is
    one), shot_distance_m, form_confidence and the metric columns."""
    out = [analyse_metric(rows, m, n_perm) for m in METRICS]
    for i, ph in zip(out, holm([i.p_value for i in out])):
        i.p_holm = ph
        i.verdict = _verdict(i)
    rank = {"consistent": 0, "unsteady": 1, "maybe": 2, "none": 3, "too_few": 4}
    out.sort(key=lambda i: (rank[i.verdict], i.p_value if i.p_value is not None else 1.0))
    return out


# --------------------------------------------------------------------------- #
# Database
# --------------------------------------------------------------------------- #
# A shot counts unless its session was reviewed and the review says it wasn't a shot
# (an extra detection: no truth_made in a session that has a score).
SHOTS_SQL = f"""
SELECT sh.session_id, COALESCE(sh.truth_made, sh.made) AS made, sh.shot_distance_m, sh.form_confidence,
       {', '.join('sh.' + m.column for m in METRICS)}
FROM shots sh
LEFT JOIN session_scores sc ON sc.session_id = sh.session_id
WHERE NOT (sc.session_id IS NOT NULL AND sh.truth_made IS NULL)
"""

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS session_scores (
        session_id   INTEGER PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
        scored_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
        settings     JSONB,
        actual INTEGER, detected INTEGER, missed INTEGER, extra INTEGER, paired INTEGER,
        correct INTEGER, false_makes INTEGER, false_misses INTEGER,
        actual_makes INTEGER, arc_measured INTEGER,
        trained_on   BOOLEAN
    )""",
    "ALTER TABLE shots ADD COLUMN IF NOT EXISTS truth_made BOOLEAN",
    """CREATE TABLE IF NOT EXISTS form_insights (
        metric            TEXT PRIMARY KEY,
        label             TEXT NOT NULL,
        unit              TEXT,
        n_makes           INTEGER,
        n_misses          INTEGER,
        make_mean         REAL,
        miss_mean         REAL,
        diff              REAL,
        effect_size       REAL,
        p_value           REAL,
        p_holm            REAL,
        sessions_agree    INTEGER,
        sessions_compared INTEGER,
        verdict           TEXT,
        verdict_text      TEXT,
        summary           TEXT,
        sort_order        INTEGER,
        computed_at       TIMESTAMPTZ NOT NULL DEFAULT now()
    )""",
]


def load_rows(dsn: str) -> list[dict]:
    import psycopg
    from psycopg.rows import dict_row

    with psycopg.connect(dsn, row_factory=dict_row) as conn:
        for sql in SCHEMA:
            conn.execute(sql)
        return conn.execute(SHOTS_SQL).fetchall()


def save(dsn: str, insights: list[Insight]) -> None:
    import psycopg

    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        for sql in SCHEMA:
            cur.execute(sql)
        cur.execute("DELETE FROM form_insights")
        for n, i in enumerate(insights):
            d = asdict(i)
            d.update(verdict_text=i.verdict_text, sort_order=n)
            cols = list(d)
            cur.execute(f"INSERT INTO form_insights ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))})",
                        [d[c] for c in cols])
        conn.commit()


def load_saved(dsn: str) -> list[dict]:
    import psycopg
    from psycopg.rows import dict_row

    with psycopg.connect(dsn, row_factory=dict_row) as conn:
        for sql in SCHEMA:
            conn.execute(sql)
        return conn.execute("SELECT * FROM form_insights ORDER BY sort_order").fetchall()


def refresh(dsn: str) -> list[Insight]:
    rows = load_rows(dsn)
    out = analyse(rows)
    save(dsn, out)
    return out


def refresh_quietly(dsn: str) -> None:
    """Refresh after processing or a review; never fails the caller."""
    try:
        refresh(dsn)
    except Exception as e:  # noqa: BLE001
        log.warning("form insights not updated: %s", e)


def _p(p: float | None) -> str:
    if p is None:
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def format_table(insights: list[Insight]) -> str:
    lines = [f"{'Metric':<30} {'makes':>5} {'misses':>6} {'diff':>9} {'d':>5} {'p':>6} {'p(adj)':>6} "
             f"{'sessions':>8}  verdict"]
    for i in insights:
        m = BY_COLUMN[i.metric]
        diff = "-" if i.diff is None else f"{i.diff:+.{m.digits}f}"
        d = "-" if i.effect_size is None else f"{i.effect_size:+.2f}"
        sess = f"{i.sessions_agree}/{i.sessions_compared}" if i.sessions_compared else "-"
        lines.append(f"{i.label:<30} {i.n_makes:>5} {i.n_misses:>6} {diff:>9} {d:>5} {_p(i.p_value):>6} "
                     f"{_p(i.p_holm):>6} {sess:>8}  {i.verdict_text}")
    found = [i for i in insights if i.verdict in ("consistent", "unsteady", "maybe")]
    if found:
        lines += [""] + [f"  {i.label}: {i.summary} ({i.verdict_text.lower()})" for i in found]
    lines += ["", "diff = makes minus misses, compared within the same session and distance; d = effect size "
              "(0.2 small, 0.5 medium, 0.8 large); p(adj) = corrected for testing "
              "several metrics at once; sessions = sessions showing the same direction."]
    return "\n".join(lines)


def cmd_insights(args, cfg) -> None:
    out = refresh(cfg.database_url)
    print(format_table(out))
