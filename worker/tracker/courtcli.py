"""Commands for shot charts and TensorRT:

  tracker court VIDEO                      # write courts/<name>.html - click the paint corners
  tracker court VIDEO --points "x,y x,y x,y x,y" --court nba   # save the calibration + check image
  tracker chart [--all | SESSION ...] [--since 2026-12-01]     # PNG shot chart(s) in charts/
  tracker engines [--video VIDEO]          # build TensorRT engines for both models
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import court
from .config import Config
from .frames import Box

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# court
# --------------------------------------------------------------------------- #
def grab_frame(video: Path, at_s: float) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    cap.set(cv2.CAP_PROP_POS_MSEC, at_s * 1000)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"no frame at {at_s}s in {video}")
    return img


def detect_rim(video: Path, cfg: Config, samples: int = 40) -> Box | None:
    """Median rim box over frames spread through the first two minutes."""
    from ultralytics import YOLO

    model = YOLO(cfg.object_model)
    names = {int(k): v.lower() for k, v in model.names.items()}
    rim_ids = {i for i, n in names.items() if n in cfg.rim_classes}
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    last = min(total - 1, int(120 * fps))
    boxes = []
    for k in range(samples):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k * last / max(samples - 1, 1)))
        ok, img = cap.read()
        if not ok:
            continue
        r = model.predict(img, conf=cfg.rim_conf, imgsz=cfg.imgsz, device=cfg.device, verbose=False)[0]
        rims = [(b, c) for b, c, k2 in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())
                if int(k2) in rim_ids]
        if rims:
            boxes.append(max(rims, key=lambda t: t[1])[0])
    cap.release()
    if not boxes:
        return None
    return Box(*map(float, np.median(boxes, axis=0)))


def parse_points(s: str) -> list[tuple[float, float]]:
    pts = [tuple(float(v) for v in p.split(",")) for p in s.replace(";", " ").split()]
    if len(pts) != 4 or any(len(p) != 2 for p in pts):
        raise SystemExit('--points needs 4 points: "x,y x,y x,y x,y"')
    return pts


def cmd_court(args, cfg: Config) -> None:
    video = Path(args.video)
    name = args.name or video.stem
    frame = grab_frame(video, args.at)
    if not args.points:
        out = cfg.courts / f"{name}.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(court.calibration_page(frame, name, args.video, args.at))
        print(f"Wrote {out}\nOpen it in a browser (on the NAS share: courts/{name}.html), click the 4 paint "
              "corners, pick the court type, then run the command it shows.")
        return
    rim = Box(*[float(v) for v in args.rim.split(",")]) if args.rim else detect_rim(video, cfg)
    cal = court.Calibration(name, args.court, (frame.shape[1], frame.shape[0]), parse_points(args.points),
                            (rim.x1, rim.y1, rim.x2, rim.y2) if rim else None)
    if not args.no_snap:
        cal, before, after = court.snap_to_lines(frame, cal)
        print(f"Lines off the painted ones: {before:.1f} px on average from your clicks"
              + (f", {after:.1f} px after snapping to the lines" if after < before else
                 " (kept as clicked: snapping didn't clearly improve it)"))
    path = cal.save(cfg.courts)
    check = cfg.courts / f"{name}_check.jpg"
    cv2.imwrite(str(check), court.draw_court_overlay(frame, cal, rim))
    print(f"Saved {path}\nCheck image: {check} - the yellow lines should sit on the court's lines.")
    if rim is None:
        print("WARNING: no rim found, so sessions can't be matched to this calibration automatically - "
              f"set COURT={name} in .env to use it")
        return
    base = cal.to_image(0.0, 0.0)
    if base is not None:
        off = (base[0] - rim.cx) / rim.w
        print(f"Floor point under the basket is {off:+.1f} rim widths left/right of the rim centre "
              "(expect within about +-1; much more means a wrong court type or point order).")
    if not args.no_relocate:
        from .relocate import relocate

        print("\nPlacing the shots of every session with this calibration (a few seconds each):")
        try:
            res = relocate(cfg)
            print(f"{sum(r.located for r in res)} shots located in {sum(1 for r in res if r.located)}/{len(res)} "
                  "sessions. Charts updated in charts/.")
        except Exception as e:  # noqa: BLE001 - the calibration is saved either way
            print(f"(couldn't relocate sessions: {e} - run `tracker relocate` later)")


# --------------------------------------------------------------------------- #
# chart
# --------------------------------------------------------------------------- #
def chart_rows(dsn: str, sessions: list[str] | None, since: datetime | None) -> list[dict]:
    import psycopg
    from psycopg.rows import dict_row

    where, params = ["sh.court_x_m IS NOT NULL"], []
    if sessions:
        where.append("(s.video_file = ANY(%s) OR regexp_replace(s.video_file, '\\.[^.]+$', '') = ANY(%s))")
        params += [sessions, sessions]
    if since:
        where.append("s.recorded_at >= %s")
        params.append(since)
    with psycopg.connect(dsn, row_factory=dict_row) as conn:
        conn.execute("ALTER TABLE shots ADD COLUMN IF NOT EXISTS truth_made BOOLEAN")
        return conn.execute(
            f"""SELECT sh.court_x_m, sh.court_y_m, sh.is_three, COALESCE(sh.truth_made, sh.made) AS made,
                       s.court_type, s.video_file
                FROM shots sh JOIN sessions s ON s.id = sh.session_id
                WHERE {' AND '.join(where)} ORDER BY sh.shot_time""",
            params,
        ).fetchall()


def render_from_db(cfg: Config, sessions: list[str] | None = None, since: datetime | None = None,
                   out: Path | None = None, title: str = "") -> Path | None:
    rows = chart_rows(cfg.database_url, sessions, since)
    if not rows:
        return None
    types = [r["court_type"] for r in rows if r["court_type"] in court.COURTS]
    kind = max(set(types), key=types.count) if types else "nba"
    if out is None:
        out = cfg.charts / (f"{Path(sessions[0]).stem}.png" if sessions and len(sessions) == 1 else "all.png")
    return court.render_chart(rows, court.COURTS[kind], out, title)


def cmd_chart(args, cfg: Config) -> None:
    since = datetime.fromisoformat(args.since) if args.since else None
    sessions = None if args.all or not args.sessions else args.sessions
    title = (sessions[0] if sessions and len(sessions) == 1 else "All sessions") + (f" since {args.since}" if since else "")
    out = render_from_db(cfg, sessions, since, Path(args.out) if args.out else None, title)
    print(f"Chart -> {out}" if out else "No located shots yet - add a court calibration (tracker court) "
          "and process a session.")


# --------------------------------------------------------------------------- #
# engines
# --------------------------------------------------------------------------- #
def source_model(path: str) -> str:
    """The .pt to export from (OBJECT_MODEL / POSE_MODEL may already point at an engine)."""
    return str(Path(path).with_suffix(".pt")) if path.endswith(".engine") else path


def newest_video(folder: Path) -> Path | None:
    from .main import VIDEO_EXT

    vids = [p for p in folder.iterdir() if p.suffix.lower() in VIDEO_EXT] if folder.is_dir() else []
    return max(vids, key=lambda p: p.stat().st_mtime) if vids else None


def cmd_engines(args, cfg: Config) -> None:
    from ultralytics import YOLO

    from .detect import inference_shape, video_info

    if args.size:
        w, h = (int(v) for v in args.size.lower().split("x"))
    else:
        video = Path(args.video) if args.video else newest_video(cfg.processed)
        if video is None:
            raise SystemExit("no video to take the frame size from - pass --video or --size 1920x1080")
        info = video_info(str(video))
        w, h = info.width, info.height
    shape = inference_shape(w, h, cfg.imgsz)
    print(f"Building engines for {w}x{h} video at IMGSZ={cfg.imgsz}: input {shape[1]}x{shape[0]}, FP16")
    out = {}
    for key, model in (("OBJECT_MODEL", cfg.object_model), ("POSE_MODEL", cfg.pose_model)):
        src = source_model(model)
        print(f"  {src} ... (a few minutes)")
        out[key] = YOLO(src).export(format="engine", imgsz=list(shape), quantize=16, batch=1,
                                    device=cfg.device, verbose=False)
    print("\nDone. Put these in .env, then `docker compose up -d tracker`:")
    for k, v in out.items():
        print(f"{k}={v}")
