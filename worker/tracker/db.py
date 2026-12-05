"""Postgres writes. Re-processing a video replaces its session."""
from __future__ import annotations

from datetime import datetime, timedelta

import psycopg

from .frames import VideoInfo

# Columns added after the first release; safe to run on every save.
MIGRATIONS = [
    "ALTER TABLE shots ADD COLUMN IF NOT EXISTS exit_speed_mps REAL",
    "ALTER TABLE shots ADD COLUMN IF NOT EXISTS make_prob REAL",
    "ALTER TABLE shots ADD COLUMN IF NOT EXISTS court_x_m REAL",
    "ALTER TABLE shots ADD COLUMN IF NOT EXISTS court_y_m REAL",
    "ALTER TABLE shots ADD COLUMN IF NOT EXISTS shot_distance_m REAL",
    "ALTER TABLE shots ADD COLUMN IF NOT EXISTS zone TEXT",
    "ALTER TABLE shots ADD COLUMN IF NOT EXISTS is_three BOOLEAN",
    "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS court TEXT",
    "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS court_type TEXT",
    "ALTER TABLE shots ADD COLUMN IF NOT EXISTS feet_x_px REAL",
    "ALTER TABLE shots ADD COLUMN IF NOT EXISTS feet_y_px REAL",
    "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS frame_w INTEGER",
    "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS frame_h INTEGER",
    "ALTER TABLE sessions ADD COLUMN IF NOT EXISTS rim REAL[]",
]


def save_session(dsn: str, info: VideoInfo, video_file: str, started: datetime, rows: list[dict],
                 court: str | None = None, court_type: str | None = None,
                 rim: tuple[float, float, float, float] | None = None) -> int:
    with psycopg.connect(dsn) as conn, conn.cursor() as cur:
        for sql in MIGRATIONS:
            cur.execute(sql)
        cur.execute("DELETE FROM sessions WHERE video_file = %s", (video_file,))
        cur.execute(
            """INSERT INTO sessions (video_file, recorded_at, fps, frame_count, duration_s, court, court_type,
                                    frame_w, frame_h, rim)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            (video_file, started, info.fps, info.frame_count, info.duration_s, court, court_type,
             info.width, info.height, list(rim) if rim else None),
        )
        session_id = cur.fetchone()[0]
        if rows:
            cols = ["session_id", "shot_time", *rows[0].keys()]
            sql = f"INSERT INTO shots ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))})"
            cur.executemany(
                sql,
                [
                    (session_id, started + timedelta(seconds=r["video_offset_s"]), *r.values())
                    for r in rows
                ],
            )
        conn.commit()
        return session_id
