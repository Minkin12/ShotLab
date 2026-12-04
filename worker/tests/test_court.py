import json
import math

import cv2
import numpy as np
import pytest

from synth import RIM, shot_frames
from tracker import court
from tracker.config import Config
from tracker.frames import Box
from tracker.main import main
from tracker.pipeline import analyze_frames, shot_row

NBA = court.COURTS["nba"]
# a plausible camera: paint corners (court metres) -> image pixels
IMG_PTS = [(1185.0, 640.0), (1265.0, 770.0), (905.0, 805.0), (880.0, 665.0)]


def _cal(name="spot", rim=(970, 292.5, 1030, 307.5), size=(1280, 720), kind="nba"):
    return court.Calibration(name, kind, size, IMG_PTS, rim)


def test_dimensions():
    assert NBA.lane_width == pytest.approx(4.877, abs=0.01)
    assert NBA.three_arc == pytest.approx(7.239, abs=0.01) and NBA.three_corner == pytest.approx(6.706, abs=0.01)
    assert court.COURTS["hs"].three_break == 0.0  # no corner straightaway beyond the basket line
    assert NBA.three_break == pytest.approx(math.sqrt(7.239**2 - 6.706**2), abs=0.01)


def test_homography_round_trip():
    cal = _cal()
    for (x, y), (cx, cy) in zip(IMG_PTS, court.paint_corners(NBA)):
        assert cal.to_court(x, y) == pytest.approx((cx, cy), abs=1e-6)
    p = cal.to_image(3.0, 5.0)
    assert cal.to_court(*p) == pytest.approx((3.0, 5.0), abs=1e-6)


@pytest.mark.parametrize("x,y,zone,three", [
    (0.0, 1.0, "paint", False),
    (0.0, 5.5, "top 2", False),
    (4.0, 4.0, "right wing 2", False),
    (-5.0, 1.5, "left baseline 2", False),
    (6.8, 0.5, "right corner 3", True),
    (-6.8, -1.0, "left corner 3", True),
    (5.5, 5.5, "right wing 3", True),
    (-5.5, 5.5, "left wing 3", True),
    (0.5, 7.6, "top 3", True),
    (0.0, 7.0, "top 2", False),  # just inside the 23'9" arc
])
def test_zones_nba(x, y, zone, three):
    assert court.classify_location(x, y, NBA) == (zone, three)


def test_zones_high_school_line_is_shorter():
    hs = court.COURTS["hs"]
    assert court.classify_location(0.0, 6.5, hs) == ("top 3", True)
    assert court.classify_location(0.0, 6.5, NBA) == ("top 2", False)
    assert court.classify_location(6.1, -0.5, hs) == ("right corner 3", True)


def test_pick_calibration_by_rim_position():
    a, b = _cal("left_spot", rim=(500, 300, 560, 315)), _cal("right_spot", rim=(970, 292, 1030, 307))
    cal, msg = court.pick_calibration([a, b], Box(975, 295, 1035, 310), (1280, 720))
    assert cal.name == "right_spot"
    cal, msg = court.pick_calibration([a, b], Box(700, 300, 760, 315), (1280, 720))  # camera moved
    assert cal is None and "tracker court" in msg
    cal, _ = court.pick_calibration([a, b], Box(975, 295, 1035, 310), (1920, 1080))  # other resolution
    assert cal is None
    cal, _ = court.pick_calibration([a, b], None, (1280, 720), forced="left_spot")
    assert cal.name == "left_spot"


def test_shots_get_located(tmp_path):
    frames, rel = shot_frames(target_x=RIM.cx)
    cfg = Config()
    shots = analyze_frames(frames, 60.0, cfg)
    cal = _cal()
    cal.save(tmp_path)
    got = court.locate_session(shots, frames, 60.0, (1280, 720), tmp_path)
    s = shots[0]
    assert got.name == "spot" and s.feet_px == (380.0, 780.0)  # synthetic ankles
    x, y = cal.to_court(380.0, 780.0)
    assert (s.court_x_m, s.court_y_m) == (round(x, 2), round(y, 2))
    assert s.shot_distance_m == pytest.approx(math.hypot(x, y), abs=0.01)
    assert (s.zone, s.is_three) == court.classify_location(x, y, NBA)
    row = shot_row(s, 60.0)
    assert row["zone"] == s.zone and row["is_three"] == s.is_three


def test_lowest_ankles_before_release_are_used():
    frames, _ = shot_frames(target_x=RIM.cx)
    shots = analyze_frames(frames, 60.0, Config())
    s = shots[0]
    jump = {f.idx for f in frames if s.release_frame - 15 <= f.idx <= s.release_frame}
    for f in frames:  # off the floor in the last 0.25 s before release
        if f.idx in jump and f.pose is not None:
            f.pose.kpts[15][1] -= 60
            f.pose.kpts[16][1] -= 60
    frame, (x, y) = court.feet_point({f.idx: f for f in frames}, s, 60.0)
    assert y == 780.0 and frame < s.release_frame - 15


def test_off_court_locations_are_dropped(tmp_path):
    frames, _ = shot_frames(target_x=RIM.cx)
    shots = analyze_frames(frames, 60.0, Config())
    far = court.Calibration("far", "nba", (1280, 720), [(1000, 700), (1010, 700), (1010, 690), (1000, 690)])
    assert court.locate_shots(shots, frames, 60.0, far) == 0 and shots[0].zone is None


def test_chart_overlay_and_page(tmp_path):
    rows = [{"court_x_m": 0.0, "court_y_m": 1.0, "made": True, "is_three": False},
            {"court_x_m": 5.5, "court_y_m": 5.5, "made": False, "is_three": True},
            {"court_x_m": None, "court_y_m": None, "made": True}]
    out = court.render_chart(rows, NBA, tmp_path / "c.png", "test")
    img = cv2.imread(str(out))
    assert img is not None and img.shape[1] == int(15.24 * 60)
    frame = np.zeros((720, 1280, 3), np.uint8)
    over = court.draw_court_overlay(frame, _cal(), Box(*RIM.__dict__.values()))
    assert (np.abs(over.astype(int) - (0, 255, 255)).sum(axis=2) < 60).sum() > 500  # yellow lines drawn
    page = court.calibration_page(frame, "spot", "/videos/processed/a.mov", 3.0)
    assert page.startswith("<!DOCTYPE html>") and "data:image/jpeg;base64," in page and "--points" in page


def _video(path, n=10, size=(1280, 720)):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, size)
    for _ in range(n):
        vw.write(np.full((size[1], size[0], 3), 80, np.uint8))
    vw.release()


def test_court_command(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VIDEO_ROOT", str(tmp_path))
    v = tmp_path / "spot.mov"
    _video(v)
    main(["court", str(v), "--at", "0.1"])
    assert (tmp_path / "courts" / "spot.html").exists()
    pts = " ".join(f"{x:g},{y:g}" for x, y in IMG_PTS)
    main(["court", str(v), "--at", "0.1", "--points", pts, "--court", "nba", "--rim", "970,292.5,1030,307.5"])
    saved = json.loads((tmp_path / "courts" / "spot.json").read_text())
    assert saved["court"] == "nba" and saved["image_size"] == [1280, 720] and saved["rim"][0] == 970
    assert (tmp_path / "courts" / "spot_check.jpg").exists()
    assert "rim widths" in capsys.readouterr().out


# corner layout where the raw homography comes out with a negative sign (every line used to vanish)
NEG_PTS = [(572.7, 974.7), (1391.9, 919.5), (1042.7, 725.5), (636.2, 528.0)]


@pytest.mark.parametrize("pts", [IMG_PTS, NEG_PTS])
def test_check_image_draws_lines_whatever_the_homography_sign(pts):
    cal = court.Calibration("t", "nba", (1920, 1080), pts)
    assert cal.to_image(0.0, 0.0) is not None
    for (x, y), (cx, cy) in zip(pts, court.paint_corners(NBA)):
        assert cal.to_image(cx, cy) == pytest.approx((x, y), abs=1e-3)
    over = court.draw_court_overlay(np.zeros((1080, 1920, 3), np.uint8), cal)
    assert (np.abs(over.astype(int) - (0, 255, 255)).sum(axis=2) < 60).sum() > 500


def _court_frame(cal, size=(1920, 1080)):
    """A blue court with white lines where `cal` says they are."""
    img = np.full((size[1], size[0], 3), (140, 80, 40), np.uint8)
    for line in court.court_lines(cal.spec):
        if len(line) > 1:
            dense = np.vstack([np.linspace(a, b, 40) for a, b in zip(line[:-1], line[1:])])
            pts = np.array([cal.to_image(x, y) for x, y in dense], np.int32)
            cv2.polylines(img, [pts], False, (245, 245, 245), 5, cv2.LINE_AA)
    return img


TRUE_PTS = [(1500.0, 420.0), (1700.0, 560.0), (700.0, 600.0), (820.0, 470.0)]


def test_snap_fixes_sloppy_clicks():
    true = court.Calibration("t", "hs", (1920, 1080), TRUE_PTS)
    frame = _court_frame(true)
    floor = [(400, 900), (1200, 800), (1000, 500), (1300, 650), (600, 700)]
    err = lambda c: np.mean([math.dist(c.to_court(*p), true.to_court(*p)) for p in floor])  # noqa: E731
    clicked_err, snapped_err = [], []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        clicked = court.Calibration("t", "hs", (1920, 1080), [(x + rng.uniform(-9, 9), y + rng.uniform(-6, 6))
                                                             for x, y in TRUE_PTS])
        snapped, before, after = court.snap_to_lines(frame, clicked)
        assert after < 0.5 * before  # lines sit on the painted ones
        clicked_err.append(err(clicked))
        snapped_err.append(err(snapped))
    assert np.mean(snapped_err) < 0.7 * np.mean(clicked_err)  # positions on the floor got more accurate


def test_snap_keeps_clicks_without_lines():
    cal = court.Calibration("t", "hs", (1920, 1080), TRUE_PTS)
    blank = np.full((1080, 1920, 3), (140, 80, 40), np.uint8)
    snapped, before, after = court.snap_to_lines(blank, cal)
    assert snapped is cal and before == after
