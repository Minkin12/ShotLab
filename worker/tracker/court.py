"""Shot locations on the court: where you shot from, how far, which zone, 2 or 3.

One-time setup per camera position (see README "Shot charts"):

  1. `tracker court VIDEO` writes courts/<name>.html with a frame from the video.
     Open it, click the four corners of the paint, pick the court type.
  2. Run the command the page shows. It saves courts/<name>.json and a check
     image courts/<name>_check.jpg with the court lines drawn back onto the frame -
     they should sit on the real lines.

Every session is matched to a calibration by where the rim is in the picture, so
several camera spots can each have their own (set COURT=<name> to force one).

Court coordinates are metres on the floor: origin directly below the basket
centre, x to the right as you face the basket, y out from the baseline towards
half court. The shot location is where your feet were just before you went up
(the lowest ankles in the 0.6 s before release), mapped through the floor
homography - so it works for jump shots too.
"""
from __future__ import annotations

import base64
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .frames import Box, FrameData, Shot

log = logging.getLogger(__name__)

FT = 0.3048
ANKLES = (15, 16)
FEET_WINDOW_S = 0.6  # look for the lowest ankles in this long before release
MAX_RIM_SHIFT = 0.5  # rim centre within this many rim widths of the calibration's = same camera spot


@dataclass(frozen=True)
class CourtSpec:
    name: str
    lane_width: float  # m
    baseline_to_basket: float  # basket centre from the inside of the baseline
    baseline_to_ft: float  # free-throw line from the baseline
    three_arc: float  # three-point radius from the basket centre
    three_corner: float  # straight corner lines, distance from the basket centre

    @property
    def three_break(self) -> float:
        """y where the corner lines turn into the arc."""
        return math.sqrt(max(self.three_arc**2 - self.three_corner**2, 0.0))


COURTS = {
    "nba": CourtSpec("NBA", 16 * FT, 63 * 0.0254, 19 * FT, 23.75 * FT, 22 * FT),
    "ncaa": CourtSpec("NCAA", 12 * FT, 63 * 0.0254, 19 * FT, 6.75, 6.60),
    "hs": CourtSpec("High school", 12 * FT, 63 * 0.0254, 19 * FT, 19.75 * FT, 19.75 * FT),
    "fiba": CourtSpec("FIBA", 4.90, 1.575, 5.80, 6.75, 6.60),
}


def paint_corners(spec: CourtSpec) -> np.ndarray:
    """Court coordinates of the 4 points you click, in click order:
    1 baseline-left, 2 baseline-right, 3 free-throw-line-right, 4 free-throw-line-left
    (left/right as you stand at the free-throw line facing the basket)."""
    w, b, ft = spec.lane_width / 2, -spec.baseline_to_basket, spec.baseline_to_ft - spec.baseline_to_basket
    return np.array([[-w, b], [w, b], [w, ft], [-w, ft]], dtype=np.float64)


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
@dataclass
class Calibration:
    name: str
    court: str  # key of COURTS
    image_size: tuple[int, int]  # w, h
    points: list[tuple[float, float]]  # 4 image points, click order
    rim: tuple[float, float, float, float] | None = None  # median rim box when calibrated

    def __post_init__(self) -> None:
        if self.court not in COURTS:
            raise ValueError(f"court must be one of {', '.join(COURTS)}")
        if len(self.points) != 4:
            raise ValueError("need exactly 4 points")
        src = np.array(self.points, dtype=np.float64)
        self.H = cv2.getPerspectiveTransform(src.astype(np.float32), paint_corners(self.spec).astype(np.float32))
        self.H_inv = np.linalg.inv(self.H)
        # A homography is only defined up to scale, sign included. Make the homogeneous w
        # positive on the court (the clicked corners), so w <= 0 really means behind the camera.
        w = [(self.H_inv @ np.array([x, y, 1.0]))[2] for x, y in paint_corners(self.spec)]
        if np.median(w) < 0:
            self.H_inv = -self.H_inv

    @property
    def spec(self) -> CourtSpec:
        return COURTS[self.court]

    def to_court(self, x: float, y: float) -> tuple[float, float]:
        p = self.H @ np.array([x, y, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def to_image(self, cx: float, cy: float) -> tuple[float, float] | None:
        p = self.H_inv @ np.array([cx, cy, 1.0])
        if p[2] <= 1e-9:  # behind the camera
            return None
        return float(p[0] / p[2]), float(p[1] / p[2])

    def to_json(self) -> dict:
        return {"name": self.name, "court": self.court, "image_size": list(self.image_size),
                "points": [list(p) for p in self.points], "rim": list(self.rim) if self.rim else None}

    @classmethod
    def from_json(cls, d: dict) -> "Calibration":
        return cls(d["name"], d["court"], tuple(d["image_size"]), [tuple(p) for p in d["points"]],
                   tuple(d["rim"]) if d.get("rim") else None)

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / f"{self.name}.json"
        p.write_text(json.dumps(self.to_json(), indent=1))
        return p


def load_calibrations(folder: Path) -> list[Calibration]:
    cals = []
    for p in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        try:
            cals.append(Calibration.from_json(json.loads(p.read_text())))
        except Exception as e:  # noqa: BLE001
            log.warning("ignoring court calibration %s: %s", p.name, e)
    return cals


def session_rim(frames: list[FrameData]) -> Box | None:
    rims = [f.rim for f in frames if f.rim is not None]
    if not rims:
        return None
    m = np.median([[r.x1, r.y1, r.x2, r.y2] for r in rims], axis=0)
    return Box(*map(float, m))


def pick_calibration(cals: list[Calibration], rim: Box | None, size: tuple[int, int],
                     forced: str | None = None) -> tuple[Calibration | None, str]:
    """The calibration for this camera spot, and a line for the log."""
    if forced:
        cal = next((c for c in cals if c.name == forced), None)
        return cal, (f"court {forced} (COURT)" if cal else f"COURT={forced}: no courts/{forced}.json")
    if rim is None:
        return None, "no rim detected - shot locations skipped"
    best, best_d = None, math.inf
    for c in cals:
        if tuple(c.image_size) != tuple(size) or c.rim is None:
            continue
        r = Box(*c.rim)
        d = math.hypot(r.cx - rim.cx, r.cy - rim.cy) / max(r.w, 1.0)
        if d <= MAX_RIM_SHIFT and 0.8 <= rim.w / max(r.w, 1.0) <= 1.25 and d < best_d:
            best, best_d = c, d
    if best is None:
        return None, (f"no court calibration for this camera spot (rim at {rim.cx:.0f},{rim.cy:.0f}, "
                      f"{size[0]}x{size[1]}) - run `tracker court` to add one")
    return best, f"court {best.name} (rim {best_d:.2f} rim widths from calibration)"


# --------------------------------------------------------------------------- #
# Zones
# --------------------------------------------------------------------------- #
def classify_location(x: float, y: float, spec: CourtSpec) -> tuple[str, bool]:
    """(zone, is_three) for a floor point in court coordinates."""
    d = math.hypot(x, y)
    side = "right" if x >= 0 else "left"
    if y <= spec.three_break:
        three = abs(x) >= spec.three_corner
    else:
        three = d >= spec.three_arc
    angle = math.degrees(math.atan2(max(y, 0.0), x))  # 0 = right baseline, 90 = straight on, 180 = left
    off_centre = abs(angle - 90)
    if three:
        if y <= spec.three_break:
            return f"{side} corner 3", True
        return ("top 3" if off_centre <= 22.5 else f"{side} wing 3"), True
    in_paint = abs(x) <= spec.lane_width / 2 and y <= spec.baseline_to_ft - spec.baseline_to_basket
    if in_paint:
        return "paint", False
    if off_centre <= 22.5:
        return "top 2", False
    return (f"{side} baseline 2" if off_centre >= 60 else f"{side} wing 2"), False


ZONES = ["paint", "left baseline 2", "left wing 2", "top 2", "right wing 2", "right baseline 2",
         "left corner 3", "left wing 3", "top 3", "right wing 3", "right corner 3"]


# --------------------------------------------------------------------------- #
# Locating shots
# --------------------------------------------------------------------------- #
def feet_point(by_idx: dict[int, FrameData], shot: Shot, fps: float) -> tuple[int, tuple[float, float]] | None:
    """(frame, image point) of the shooter's feet just before the shot: the frame in the
    0.6 s before release where the ankles are lowest in the picture (still on the floor)."""
    ref = shot.release_frame if shot.release_frame is not None else shot.up_frame
    best = None
    for i in range(ref - int(FEET_WINDOW_S * fps), ref + 1):
        f = by_idx.get(i)
        if f is None or f.pose is None:
            continue
        ankles = [p for k in ANKLES if (p := f.pose.point(k)) is not None]
        if not ankles:
            continue
        p = np.mean(ankles, axis=0)
        if best is None or p[1] > best[1][1]:
            best = (i, (float(p[0]), float(p[1])))
    return best


def locate_shots(shots: list[Shot], frames: list[FrameData], fps: float, cal: Calibration) -> int:
    """Set court position, distance, zone and 2/3 on each shot. Returns how many were located."""
    by_idx = {f.idx: f for f in frames}
    spec, n = cal.spec, 0
    for s in shots:
        fp = feet_point(by_idx, s, fps)
        if fp is None:
            continue
        x, y = cal.to_court(*fp[1])
        if not (-9.0 <= x <= 9.0 and -spec.baseline_to_basket - 0.5 <= y <= 13.0):
            log.info("shot %d: location (%.1f, %.1f) m is off the court - skipped", s.number, x, y)
            continue
        s.feet_frame, s.feet_px = fp
        s.court_x_m, s.court_y_m = round(x, 2), round(y, 2)
        s.shot_distance_m = round(math.hypot(x, y), 2)
        s.zone, s.is_three = classify_location(x, y, spec)
        n += 1
    return n


def locate_session(shots: list[Shot], frames: list[FrameData], fps: float, size: tuple[int, int],
                   folder: Path, forced: str | None = None) -> Calibration | None:
    cal, msg = pick_calibration(load_calibrations(folder), session_rim(frames), size, forced)
    log.info(msg)
    if cal is not None and shots:
        n = locate_shots(shots, frames, fps, cal)
        log.info("shot locations: %d/%d (%s court)", n, len(shots), cal.spec.name)
    return cal


# --------------------------------------------------------------------------- #
# Snapping a calibration to the painted lines
# --------------------------------------------------------------------------- #
def line_samples(spec: CourtSpec, per_segment: int = 25) -> np.ndarray:
    """Points along the painted lines: baseline, lane, free-throw circle, three-point line."""
    lines = court_lines(spec)
    return np.vstack([np.vstack([np.linspace(a, b, per_segment) for a, b in zip(ln[:-1], ln[1:])])
                      for ln in lines[:4]])


def white_lines(frame: np.ndarray) -> np.ndarray:
    """Mask of bright, unsaturated pixels: painted court lines."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return ((hsv[:, :, 2] > 175) & (hsv[:, :, 1] < 50)).astype(np.uint8)


def snap_to_lines(frame: np.ndarray, cal: Calibration) -> tuple[Calibration, float, float]:
    """Nudge the 4 clicked points so the court's lines land on the painted ones.

    Clicks are a few pixels off, and at the far corners that error is magnified across the
    court. This fits the projected baseline, free-throw circle and three-point line to the
    white lines in the frame, starting from the clicks. Only lines near where the clicks put
    them count, no corner may move more than 2% of the frame width, and the result is kept only
    if it fits clearly better. Returns (calibration, mean px off before, after).
    """
    from scipy.optimize import minimize

    h, w = frame.shape[:2]
    cap = w / 100  # pixels: an error this big counts the same as a missing line
    samples = np.c_[line_samples(cal.spec), np.ones(len(line_samples(cal.spec)))]
    dst = paint_corners(cal.spec).astype(np.float32)
    white = white_lines(frame)
    # only white near where the clicked calibration puts the lines (not other courts' lines)
    band = np.zeros_like(white)
    for p in samples @ cal.H_inv.T:
        if p[2] > 0 and 0 <= p[0] / p[2] < w and 0 <= p[1] / p[2] < h:
            cv2.circle(band, (int(p[0] / p[2]), int(p[1] / p[2])), int(3 * cap), 1, -1)
    dist = np.minimum(cv2.distanceTransform(1 - white * band, cv2.DIST_L2, 3), cap)

    def cost(flat: np.ndarray) -> float:
        try:
            hi = np.linalg.inv(cv2.getPerspectiveTransform(flat.reshape(4, 2).astype(np.float32), dst))
        except (cv2.error, np.linalg.LinAlgError):
            return cap
        if np.median(samples[:: 10] @ hi.T[:, 2]) < 0:
            hi = -hi
        p = samples @ hi.T
        ok = p[:, 2] > 0
        u, v = p[ok, 0] / p[ok, 2], p[ok, 1] / p[ok, 2]
        inside = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        if inside.sum() < 100:
            return cap
        return float(dist[v[inside].astype(int), u[inside].astype(int)].mean())

    start = np.array(cal.points, dtype=float)
    click_px = w / 400  # how far off a careful click typically is (about 5 px at 1920)

    def objective(flat: np.ndarray) -> float:
        # fit the lines, but stay near the clicks: they pin down what the lines alone can't
        shift = ((flat.reshape(4, 2) - start) ** 2).sum(axis=1).mean() / click_px**2
        return cost(flat) + 0.1 * shift

    before = cost(start.ravel())
    if white[band > 0].sum() < 200:  # no painted lines to snap to (dark lines, bad frame)
        return cal, before, before
    res = minimize(objective, start.ravel(), method="Powell", options={"xtol": 0.2, "maxfev": 4000})
    after = cost(res.x)
    moved = np.linalg.norm(res.x.reshape(4, 2) - start, axis=1).max()
    if after > 0.8 * before or moved > 0.02 * w:
        return cal, before, before
    snapped = Calibration(cal.name, cal.court, cal.image_size, [tuple(map(float, p)) for p in res.x.reshape(4, 2)],
                          cal.rim)
    return snapped, before, after


# --------------------------------------------------------------------------- #
# Drawing: court lines (in court coordinates), check image, chart
# --------------------------------------------------------------------------- #
def court_lines(spec: CourtSpec, n_arc: int = 60) -> list[np.ndarray]:
    """Polylines (court metres) for the half court near the basket."""
    b, ft, w = -spec.baseline_to_basket, spec.baseline_to_ft - spec.baseline_to_basket, spec.lane_width / 2
    side = 7.62  # half the width of a 50 ft court; drawn only as far as the corners
    lines = [
        np.array([[-side, b], [side, b]]),  # baseline
        np.array([[-w, b], [-w, ft], [w, ft], [w, b]]),  # lane
    ]
    t = np.linspace(0, math.pi, n_arc)
    lines.append(np.c_[1.83 * np.cos(t) + 0, 1.83 * np.sin(t) + ft])  # free-throw circle (top half)
    yb = spec.three_break
    a0 = math.atan2(yb, spec.three_corner)
    t = np.linspace(a0, math.pi - a0, n_arc)
    arc = np.c_[spec.three_arc * np.cos(t), spec.three_arc * np.sin(t)]
    lines.append(np.vstack([[spec.three_corner, b], [spec.three_corner, yb], arc, [-spec.three_corner, yb],
                            [-spec.three_corner, b]]))
    lines.append(np.array([[0.0, 0.0]]))  # basket (a point)
    return lines


def draw_court_overlay(img: np.ndarray, cal: Calibration, rim: Box | None = None) -> np.ndarray:
    """The calibration check: court lines projected onto the frame (should sit on the real ones)."""
    out = img.copy()
    for line in court_lines(cal.spec):
        if len(line) == 1:  # the floor point under the basket
            p = cal.to_image(*line[0])
            if p is not None:
                cv2.circle(out, (int(p[0]), int(p[1])), 8, (0, 255, 255), 2)
            continue
        dense = np.vstack([np.linspace(a, b, 20) for a, b in zip(line[:-1], line[1:])])  # smooth curves
        run: list[tuple[float, float]] = []
        for x, y in dense:  # break the line where it goes behind the camera
            p = cal.to_image(x, y)
            if p is not None and abs(p[0]) < 1e5 and abs(p[1]) < 1e5:
                run.append(p)
                continue
            if len(run) > 1:
                cv2.polylines(out, [np.array(run, np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)
            run = []
        if len(run) > 1:
            cv2.polylines(out, [np.array(run, np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(cal.points, 1):
        cv2.circle(out, (int(x), int(y)), 6, (255, 0, 255), -1)
        cv2.putText(out, str(i), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)
    if rim is not None:
        cv2.rectangle(out, (int(rim.x1), int(rim.y1)), (int(rim.x2), int(rim.y2)), (0, 165, 255), 2)
        base = cal.to_image(0.0, 0.0)
        if base is not None:  # the basket's floor point should be (roughly) straight below the rim
            cv2.line(out, (int(rim.cx), int(rim.y2)), (int(base[0]), int(base[1])), (0, 165, 255), 1)
    return out


def render_chart(shots: list[dict], spec: CourtSpec, out: Path, title: str = "", scale: int = 60) -> Path:
    """Half-court chart: green circles = makes, red X = misses. `shots` are dicts with
    court_x_m, court_y_m and made."""
    w_m, top = 15.24, 9.5
    W, Hh, pad = int(w_m * scale), int((top + spec.baseline_to_basket) * scale), 70
    img = np.full((Hh + pad, W, 3), 245, np.uint8)

    def px(x: float, y: float) -> tuple[int, int]:
        return int(round((x + w_m / 2) * scale)), int(round(pad + (y + spec.baseline_to_basket) * scale))

    for line in court_lines(spec):
        pts = np.array([px(x, y) for x, y in line], np.int32)
        if len(pts) == 1:
            cv2.circle(img, tuple(pts[0]), int(0.23 * scale), (0, 110, 255), 2)
        else:
            cv2.polylines(img, [pts], False, (90, 90, 90), 2, cv2.LINE_AA)
    makes = att = threes = three_makes = 0
    for s in shots:
        if s.get("court_x_m") is None:
            continue
        x, y = px(s["court_x_m"], s["court_y_m"])
        att += 1
        three = bool(s.get("is_three"))
        threes += three
        if s["made"]:
            makes += 1
            three_makes += three
            cv2.circle(img, (x, y), 9, (40, 160, 40), 2, cv2.LINE_AA)
        else:
            cv2.line(img, (x - 7, y - 7), (x + 7, y + 7), (40, 40, 210), 2, cv2.LINE_AA)
            cv2.line(img, (x - 7, y + 7), (x + 7, y - 7), (40, 40, 210), 2, cv2.LINE_AA)
    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "-"  # noqa: E731
    head = f"{title}   {makes}/{att} ({pct(makes, att)})   3PT {three_makes}/{threes} ({pct(three_makes, threes)})"
    cv2.putText(img, head.strip(), (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 30), 2, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    return out


# --------------------------------------------------------------------------- #
# The click-the-corners page
# --------------------------------------------------------------------------- #
def calibration_page(frame: np.ndarray, name: str, video_in_container: str, at_s: float) -> str:
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise RuntimeError("could not encode the frame")
    b64 = base64.b64encode(jpg.tobytes()).decode()
    h, w = frame.shape[:2]
    courts = "".join(f'<option value="{k}"{" selected" if k == "nba" else ""}>{v.name}</option>'
                     for k, v in COURTS.items())
    return _PAGE.replace("__IMG__", b64).replace("__W__", str(w)).replace("__H__", str(h)) \
        .replace("__NAME__", name).replace("__VIDEO__", video_in_container).replace("__AT__", f"{at_s:g}") \
        .replace("__COURTS__", courts)


_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>ShotLab court setup: __NAME__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font:15px/1.45 -apple-system,system-ui,sans-serif;margin:0;background:#111;color:#eee}
 header{padding:14px 18px;display:flex;gap:24px;align-items:flex-start;flex-wrap:wrap}
 h1{font-size:18px;margin:0 0 6px} ol{margin:4px 0 0 18px;padding:0} button,select{font:inherit;padding:4px 10px}
 #wrap{position:relative;margin:0 18px} canvas{width:100%;height:auto;cursor:crosshair;display:block;border-radius:6px}
 #cmd{margin:12px 18px 24px;padding:10px;background:#222;border-radius:6px;font:13px ui-monospace,monospace;white-space:pre-wrap;word-break:break-all}
 .muted{color:#9a9a9a}
</style></head><body>
<header>
 <div><h1>Court setup: __NAME__</h1>
  <div class="muted">Click the 4 corners of the paint, in this order (left/right as you stand at the free-throw line facing the basket):</div>
  <ol><li>baseline, left lane line</li><li>baseline, right lane line</li><li>free-throw line, right end</li><li>free-throw line, left end</li></ol>
  <div class="muted">Click where the lines meet the floor, in the middle of the painted lines. Zoom the browser for precision.</div>
 </div>
 <svg width="190" height="130" viewBox="-20 0 190 130" aria-label="paint corners">
  <line x1="5" y1="15" x2="145" y2="15" stroke="#888" stroke-width="2"/>
  <rect x="45" y="15" width="60" height="80" fill="#3a2a1a" stroke="#ccc" stroke-width="2"/>
  <circle cx="75" cy="27" r="5" fill="none" stroke="#f80" stroke-width="2"/>
  <g fill="#f0f" font-size="13"><text x="30" y="12">1</text><text x="110" y="12">2</text><text x="110" y="110">3</text><text x="30" y="110">4</text></g>
  <text x="75" y="125" fill="#aaa" font-size="11" text-anchor="middle">you, facing the basket</text>
 </svg>
 <div>Court: <select id="court">__COURTS__</select><br><br>
  <button id="undo">Undo</button> <button id="clear">Clear</button></div>
</header>
<div id="wrap"><canvas id="c" width="__W__" height="__H__"></canvas></div>
<div id="cmd">Click 4 points...</div>
<script>
const img = new Image(), c = document.getElementById('c'), g = c.getContext('2d'), pts = [];
img.onload = draw; img.src = 'data:image/jpeg;base64,__IMG__';
function draw(){
  g.drawImage(img,0,0);
  g.lineWidth = 3; g.strokeStyle = '#ff0'; g.fillStyle = '#f0f'; g.font = 'bold 28px sans-serif';
  if (pts.length > 1){ g.beginPath(); pts.forEach((p,i)=> i? g.lineTo(p[0],p[1]) : g.moveTo(p[0],p[1]));
    if (pts.length === 4) g.closePath(); g.stroke(); }
  pts.forEach((p,i)=>{ g.beginPath(); g.arc(p[0],p[1],7,0,7); g.fill(); g.fillText(i+1,p[0]+10,p[1]-10); });
  const cmd = document.getElementById('cmd');
  if (pts.length < 4){ cmd.textContent = `Click point ${pts.length+1} of 4...`; return; }
  const p = pts.map(q=>q.map(v=>Math.round(v)).join(',')).join(' ');
  cmd.textContent = 'cd ~/homelab/ShotLab && docker compose run --rm --no-deps tracker court __VIDEO__ \\\\\\n'
    + `  --name __NAME__ --at __AT__ --court ${document.getElementById('court').value} --points "${p}"`;
}
c.addEventListener('click', e => { if (pts.length >= 4) return; const r = c.getBoundingClientRect();
  pts.push([(e.clientX-r.left)*c.width/r.width, (e.clientY-r.top)*c.height/r.height]); draw(); });
document.getElementById('undo').onclick = () => { pts.pop(); draw(); };
document.getElementById('clear').onclick = () => { pts.length = 0; draw(); };
document.getElementById('court').onchange = draw;
</script></body></html>
"""
