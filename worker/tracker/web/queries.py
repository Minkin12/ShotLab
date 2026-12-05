"""Database queries for the web app.

Every query uses the same rule for which shots count: your reviewed result where there
is one (truth_made), else the tracker's; in a reviewed session, detections the review
said weren't shots are left out.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

from ..insights import MIN_FORM_CONFIDENCE, SCHEMA as INSIGHTS_SCHEMA

def connect(dsn: str):
    """A connection that returns rows as dicts, with every table and column the app reads in place."""
    import psycopg
    from psycopg.rows import dict_row

    from ..db import MIGRATIONS

    conn = psycopg.connect(dsn, row_factory=dict_row)
    for sql in MIGRATIONS + INSIGHTS_SCHEMA:
        conn.execute(sql)
    return conn


RANGES = {"30d": ("Last 30 days", 30), "90d": ("Last 90 days", 90), "365d": ("Last year", 365), "all": ("All time", None)}
DEFAULT_RANGE = "90d"
ZONE_ORDER = ["left corner 3", "left wing 3", "top 3", "right wing 3", "right corner 3",
              "left baseline 2", "left wing 2", "top 2", "right wing 2", "right baseline 2", "paint"]
SUSPECT_EXIT = 1.8  # m/s: a "make" leaving the rim faster than this may have fallen past it
FT = 0.3048


@dataclass
class Range:
    key: str
    label: str
    since: datetime | None
    until: datetime | None
    start: str = ""  # custom range, as typed (YYYY-MM-DD)
    end: str = ""

    @property
    def query(self) -> str:
        if self.key == "custom":
            return f"range=custom&from={self.start}&to={self.end}"
        return f"range={self.key}"

    @property
    def params(self) -> dict:
        return {"since": self.since, "until": self.until}


def parse_range(key: str | None, start: str | None = None, end: str | None = None,
                now: datetime | None = None) -> Range:
    now = now or datetime.now(timezone.utc)
    if key == "custom":
        try:
            s = date.fromisoformat(start) if start else None
            e = date.fromisoformat(end) if end else None
        except ValueError:
            s = e = None
        if s or e:
            since = datetime.combine(s, time.min, timezone.utc) if s else None
            until = datetime.combine(e + timedelta(days=1), time.min, timezone.utc) if e else None
            label = f"{s.isoformat() if s else 'start'} to {e.isoformat() if e else 'now'}"
            return Range("custom", label, since, until, start or "", end or "")
    key = key if key in RANGES else DEFAULT_RANGE
    label, days = RANGES[key]
    return Range(key, label, now - timedelta(days=days) if days else None, None)


SHOTS_CTE = """
WITH s AS (
  SELECT sh.*, COALESCE(sh.truth_made, sh.made) AS real, se.recorded_at, se.video_file,
         (sh.form_confidence IS NULL OR sh.form_confidence >= {conf}) AS pose_ok
  FROM shots sh
  JOIN sessions se ON se.id = sh.session_id
  LEFT JOIN session_scores sc ON sc.session_id = sh.session_id
  WHERE NOT (sc.session_id IS NOT NULL AND sh.truth_made IS NULL)
    AND (%(since)s::timestamptz IS NULL OR se.recorded_at >= %(since)s)
    AND (%(until)s::timestamptz IS NULL OR se.recorded_at < %(until)s)
)
""".format(conf=MIN_FORM_CONFIDENCE)


def pct(m, a):
    return 100.0 * m / a if a else None


def totals(conn, rng: Range) -> dict:
    return conn.execute(SHOTS_CTE + """
SELECT count(DISTINCT session_id) AS sessions, count(*) AS attempts, count(*) FILTER (WHERE real) AS makes,
       count(*) FILTER (WHERE is_three) AS threes, count(*) FILTER (WHERE is_three AND real) AS three_makes,
       count(*) FILTER (WHERE NOT is_three) AS twos, count(*) FILTER (WHERE NOT is_three AND real) AS two_makes,
       count(zone) AS located,
       avg(launch_angle_deg) AS launch, avg(release_elbow_angle) FILTER (WHERE pose_ok) AS elbow
FROM s""", rng.params).fetchone()


def per_session(conn, rng: Range) -> list[dict]:
    return conn.execute(SHOTS_CTE + """
SELECT session_id, min(recorded_at) AS recorded_at, min(video_file) AS video_file,
       count(*) AS attempts, count(*) FILTER (WHERE real) AS makes,
       stddev(launch_angle_deg) AS sd_launch, stddev(release_elbow_angle) FILTER (WHERE pose_ok) AS sd_elbow,
       count(*) FILTER (WHERE zone = 'paint') AS paint_a, count(*) FILTER (WHERE zone = 'paint' AND real) AS paint_m,
       count(*) FILTER (WHERE NOT is_three AND zone <> 'paint') AS mid_a,
       count(*) FILTER (WHERE NOT is_three AND zone <> 'paint' AND real) AS mid_m,
       count(*) FILTER (WHERE is_three) AS three_a, count(*) FILTER (WHERE is_three AND real) AS three_m
FROM s GROUP BY session_id ORDER BY 2""", rng.params).fetchall()


def by_zone(conn, rng: Range) -> list[dict]:
    rows = conn.execute(SHOTS_CTE + """
SELECT zone, count(*) AS attempts, count(*) FILTER (WHERE real) AS makes, avg(shot_distance_m) AS dist
FROM s WHERE zone IS NOT NULL GROUP BY zone""", rng.params).fetchall()
    return sorted(rows, key=lambda r: ZONE_ORDER.index(r["zone"]) if r["zone"] in ZONE_ORDER else 99)


def by_bucket(conn, rng: Range, expr: str, size: float, min_shots: int = 3, pose: bool = False) -> list[dict]:
    """Make % in buckets of `expr` (a trusted column expression, not user input)."""
    return conn.execute(SHOTS_CTE + f"""
SELECT floor(({expr}) / {size}) * {size} AS lo, count(*) AS attempts, count(*) FILTER (WHERE real) AS makes
FROM s WHERE ({expr}) IS NOT NULL {'AND pose_ok' if pose else ''}
GROUP BY 1 HAVING count(*) >= {min_shots} ORDER BY 1""", rng.params).fetchall()


def chart_rows(conn, rng: Range) -> list[dict]:
    return conn.execute(SHOTS_CTE + """
SELECT s.court_x_m, s.court_y_m, s.is_three, s.real AS made, se.court_type
FROM s JOIN sessions se ON se.id = s.session_id
WHERE s.court_x_m IS NOT NULL ORDER BY s.shot_time""", rng.params).fetchall()


SHOT_FILTERS = {
    "all": "TRUE",
    "makes": "real",
    "misses": "NOT real",
    "suspect": f"made AND (exit_speed_mps > {SUSPECT_EXIT} OR make_prob < 0.5)",
    "changed": "truth_made IS NOT NULL AND truth_made <> made",
}


SHOTS_LIMIT = 500


def shots(conn, rng: Range, which: str = "all", zone: str | None = None, session_id: int | None = None,
          limit: int = SHOTS_LIMIT) -> list[dict]:
    where = [SHOT_FILTERS.get(which, "TRUE")]
    params = dict(rng.params, zone=zone, sid=session_id, limit=limit)
    if zone:
        where.append("zone = %(zone)s")
    if session_id:
        where.append("session_id = %(sid)s")
    return conn.execute(SHOTS_CTE + f"""
SELECT * FROM s WHERE {' AND '.join(where)} ORDER BY shot_time DESC LIMIT %(limit)s""", params).fetchall()


def accuracy(conn, rng: Range) -> list[dict]:
    return conn.execute("""
SELECT se.id, se.video_file, se.recorded_at, sc.*
FROM session_scores sc JOIN sessions se ON se.id = sc.session_id
WHERE (%(since)s::timestamptz IS NULL OR se.recorded_at >= %(since)s)
  AND (%(until)s::timestamptz IS NULL OR se.recorded_at < %(until)s)
ORDER BY se.recorded_at DESC""", rng.params).fetchall()


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #
SESSIONS_SQL = """
SELECT s.id, s.video_file, s.recorded_at, s.duration_s,
       count(sh.id) FILTER (WHERE sc.session_id IS NULL OR sh.truth_made IS NOT NULL) AS attempts,
       count(sh.id) FILTER (WHERE (sc.session_id IS NULL OR sh.truth_made IS NOT NULL)
                            AND COALESCE(sh.truth_made, sh.made)) AS makes,
       count(sh.id) AS detected,
       sc.correct, sc.paired, sc.actual, sc.false_makes, sc.false_misses, sc.missed, sc.extra
FROM sessions s
LEFT JOIN shots sh ON sh.session_id = s.id
LEFT JOIN session_scores sc ON sc.session_id = s.id
GROUP BY s.id, sc.session_id
ORDER BY s.recorded_at DESC
"""


def sessions(conn) -> list[dict]:
    return conn.execute(SESSIONS_SQL).fetchall()


def session(conn, sid: int) -> dict | None:
    return conn.execute(
        """SELECT s.*, sc.session_id IS NOT NULL AS reviewed, sc.correct, sc.paired, sc.actual,
                  sc.false_makes, sc.false_misses, sc.missed, sc.extra, sc.scored_at
           FROM sessions s LEFT JOIN session_scores sc ON sc.session_id = s.id WHERE s.id = %s""", (sid,)
    ).fetchone()


def session_shots(conn, sid: int) -> list[dict]:
    return conn.execute("SELECT * FROM shots WHERE session_id = %s ORDER BY shot_number", (sid,)).fetchall()


def other_sessions(conn, sid: int) -> dict[int, tuple[bool, list[dict]]]:
    """{session id: (reviewed, shots)} for every session but this one."""
    out: dict[int, tuple[bool, list[dict]]] = {}
    for r in conn.execute(
        """SELECT sh.*, sc.session_id IS NOT NULL AS reviewed FROM shots sh
           LEFT JOIN session_scores sc ON sc.session_id = sh.session_id
           WHERE sh.session_id <> %s ORDER BY sh.session_id, sh.shot_number""", (sid,)
    ):
        out.setdefault(r["session_id"], (r["reviewed"], []))[1].append(r)
    return out


def shot_location(conn, shot_id: int) -> dict | None:
    return conn.execute("SELECT session_id, shot_number FROM shots WHERE id = %s", (shot_id,)).fetchone()


def set_truth(conn, shot_id: int, made: bool | None) -> None:
    conn.execute("UPDATE shots SET truth_made = %s WHERE id = %s", (made, shot_id))


def form_insights(conn) -> list[dict]:
    return conn.execute("SELECT * FROM form_insights ORDER BY sort_order").fetchall()
