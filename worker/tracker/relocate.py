"""`tracker relocate`: map shots onto the court again, without re-processing any video.

Every shot keeps where the shooter's feet were in the picture (shots.feet_x_px / feet_y_px).
When a court calibration is added or fixed, this re-aligns each session to it (using a few frames
of the session's video and its saved rim position) and maps those feet again - seconds per
session. `tracker court ... --points` runs it for every session automatically.

  python -m tracker.main relocate                 # every session
  python -m tracker.main relocate SESSION ...     # just these (video name, with or without extension)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from . import court
from .config import Config
from .frames import Box

log = logging.getLogger(__name__)


@dataclass
class Result:
    video_file: str
    located: int
    shots: int
    note: str


def _sessions(conn, only: list[str] | None) -> list[dict]:
    from .db import MIGRATIONS

    for sql in MIGRATIONS:  # an older database: add the columns first
        conn.execute(sql)
    rows = conn.execute("SELECT id, video_file, frame_w, frame_h, rim FROM sessions ORDER BY recorded_at").fetchall()
    if only:
        rows = [r for r in rows if r["video_file"] in only or Path(r["video_file"]).stem in only]
    return rows


def relocate_session(conn, cfg: Config, s: dict, cals: list[court.Calibration]) -> Result:
    shots = conn.execute(
        "SELECT id, feet_x_px, feet_y_px FROM shots WHERE session_id = %s ORDER BY shot_number", (s["id"],)
    ).fetchall()
    with_feet = [r for r in shots if r["feet_x_px"] is not None]
    name = s["video_file"]
    if not shots:
        return Result(name, 0, 0, "no shots")
    if not with_feet:
        return Result(name, 0, len(shots), "no feet positions saved - re-process it once (processed before this update)")
    if not s["rim"] or not s["frame_w"]:
        return Result(name, 0, len(shots), "no rim position saved - re-process it once")
    video = cfg.processed / name
    frame = court.background(video) if video.exists() else None
    cal, msg = court.align_session(cals, Box(*s["rim"]), (s["frame_w"], s["frame_h"]), frame, cfg.court)
    # clear the old locations first: a session that can't be placed any more shouldn't keep stale ones
    conn.execute(f"UPDATE shots SET {', '.join(f'{k} = NULL' for k in court.LOCATION_FIELDS)} "
                 "WHERE session_id = %s", (s["id"],))
    conn.execute("UPDATE sessions SET court = %s, court_type = %s WHERE id = %s",
                 (cal.name if cal else None, cal.court if cal else None, s["id"]))
    if cal is None:
        return Result(name, 0, len(shots), msg if video.exists() else f"video not in processed/ - {msg}")
    n = 0
    for r in with_feet:
        loc = court.place((r["feet_x_px"], r["feet_y_px"]), cal)
        if loc is None:
            continue
        conn.execute(f"UPDATE shots SET {', '.join(f'{k} = %s' for k in loc)} WHERE id = %s", [*loc.values(), r["id"]])
        n += 1
    if frame is not None:  # the same check image processing writes
        import cv2

        cfg.debug.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(cfg.debug / f"{Path(name).stem}_court.jpg"), court.draw_court_overlay(frame, cal, Box(*s["rim"])))
    return Result(name, n, len(shots), msg)


def relocate(cfg: Config, only: list[str] | None = None, charts: bool = True) -> list[Result]:
    import psycopg
    from psycopg.rows import dict_row

    cals = court.load_calibrations(cfg.courts)
    out = []
    with psycopg.connect(cfg.database_url, row_factory=dict_row) as conn:
        for s in _sessions(conn, only):
            res = relocate_session(conn, cfg, s, cals)
            conn.commit()
            out.append(res)
            print(f"  {res.video_file}: {res.located}/{res.shots} located - {res.note}", flush=True)
    if charts and any(r.located for r in out):
        from .courtcli import render_from_db

        for r in out:
            if r.located:
                render_from_db(cfg, [r.video_file], title=Path(r.video_file).stem)
        render_from_db(cfg, title="All sessions")
    return out


def cmd_relocate(args, cfg: Config) -> None:
    if not court.load_calibrations(cfg.courts):
        raise SystemExit("no court calibrations yet - run `tracker court` first")
    print("Relocating shots (a few seconds per session):")
    res = relocate(cfg, args.sessions or None)
    done = sum(r.located for r in res)
    print(f"\n{done} shots located in {sum(1 for r in res if r.located)}/{len(res)} sessions."
          + (" Charts updated in charts/." if done else ""))
