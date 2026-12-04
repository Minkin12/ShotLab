import json

import cv2
import numpy as np
import pytest

from synth import RIM, shot_frames
from tracker import detect
from tracker.config import Config
from tracker.detect import Detector, engine_imgsz, inference_shape, merge_windows, pose_windows
from tracker.frames import FrameData
from tracker.main import main
from tracker.pipeline import analyze_frames

FPS = 60.0
BITS, BLOCK = 14, 32


def _encode(idx: int) -> np.ndarray:
    img = np.zeros((BLOCK, BITS * BLOCK, 3), np.uint8)
    for b in range(BITS):
        if idx >> b & 1:
            img[:, b * BLOCK:(b + 1) * BLOCK] = 255
    return img


def _decode(img: np.ndarray) -> int:
    return sum(1 << b for b in range(BITS) if img[4:-4, b * BLOCK + 4:(b + 1) * BLOCK - 4].mean() > 127)


def _session():
    """Three shots with idle time between them, as one contiguous list of frames."""
    frames = []
    for target, gap in ((RIM.cx, 200), (RIM.cx + 50, 300), (RIM.cx, 250)):
        start = len(frames) + gap
        frames += [FrameData(idx=i, t=i / FPS) for i in range(len(frames), start)]
        fr, _ = shot_frames(target_x=target, start=start)
        frames += fr
    return frames


class FakeDetector(Detector):
    """Real two-pass logic; detections come from the synthetic frames via the index in each image."""

    def __init__(self, cfg, truth):
        self.cfg, self.truth, self.engines, self.pose_calls = cfg, truth, {}, []

    def _objects(self, img, last_ball):
        f = self.truth[_decode(img)]
        return f.ball, f.rim

    def _shooter(self, img, ball):
        i = _decode(img)
        self.pose_calls.append(i)
        return self.truth[i].pose


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    frames = _session()
    path = tmp_path_factory.mktemp("v") / "s.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (BITS * BLOCK, BLOCK))
    for f in frames:
        vw.write(_encode(f.idx))
    vw.release()
    return path, frames


def test_encoding_survives_the_codec(video):
    path, frames = video
    cap = cv2.VideoCapture(str(path))
    got = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        got.append(_decode(img))
    assert got == [f.idx for f in frames]


def test_pose_only_around_shots_gives_the_same_results(video):
    path, frames = video
    cfg = Config()
    cfg.pose_frames = "shots"
    det = FakeDetector(cfg, {f.idx: f for f in frames})
    info, got = det.run(str(path))
    assert len(got) == len(frames)
    windows = pose_windows(got, FPS, cfg)
    assert len(windows) == 3
    assert det.pose_calls == [i for lo, hi in windows for i in range(lo, hi + 1)]
    assert len(det.pose_calls) < 0.75 * len(frames)

    def summary(fr):
        return [(s.number, s.release_frame, s.made, s.launch_angle_deg, s.form)
                for s in analyze_frames(fr, FPS, cfg)]

    assert summary(got) == summary(frames)  # identical to pose on every frame


def test_pose_every_frame_mode(video):
    path, frames = video
    cfg = Config()
    cfg.pose_frames = "all"
    det = FakeDetector(cfg, {f.idx: f for f in frames})
    _, got = det.run(str(path))
    assert det.pose_calls == [f.idx for f in frames] and len(got) == len(frames)


def test_merge_windows():
    assert merge_windows([(50, 60), (0, 10), (11, 20), (55, 70)]) == [(0, 20), (50, 70)]


def test_inference_shape():
    assert inference_shape(1920, 1080, 1280) == (736, 1280)
    assert inference_shape(1920, 1080, 960) == (544, 960)
    assert inference_shape(1080, 1920, 1280) == (1280, 736)  # portrait
    assert inference_shape(3840, 2160, 1280) == (736, 1280)


def test_engine_metadata(tmp_path):
    p = tmp_path / "m.engine"
    meta = json.dumps({"imgsz": [736, 1280], "batch": 1}).encode()
    p.write_bytes(len(meta).to_bytes(4, "little", signed=True) + meta + b"\x00ENGINE")
    assert engine_imgsz(p) == (736, 1280)
    (tmp_path / "bad.engine").write_bytes(b"\xff\xff\xff\x7fgarbage")
    assert engine_imgsz(tmp_path / "bad.engine") is None
    assert engine_imgsz(tmp_path / "missing.engine") is None


def test_engine_shape_warning(tmp_path, caplog):
    p = tmp_path / "ball.engine"
    meta = json.dumps({"imgsz": [736, 1280]}).encode()
    p.write_bytes(len(meta).to_bytes(4, "little", signed=True) + meta)
    det = FakeDetector(Config(), {})
    det.cfg.imgsz, det.engines = 1280, {str(p): engine_imgsz(p)}
    det.check_engines(detect.VideoInfo("x", 60, 10, 1920, 1080))
    assert "re-run" not in caplog.text
    det.check_engines(detect.VideoInfo("x", 60, 10, 1080, 1920))  # portrait video
    assert "re-run `tracker engines`" in caplog.text


def test_engines_command(tmp_path, monkeypatch, capsys):
    calls = []

    class FakeYOLO:
        def __init__(self, path):
            self.path = path

        def export(self, **kw):
            calls.append((self.path, kw))
            return self.path.replace(".pt", ".engine")

    import ultralytics
    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    monkeypatch.setenv("VIDEO_ROOT", str(tmp_path))
    monkeypatch.setenv("IMGSZ", "1280")
    monkeypatch.setenv("OBJECT_MODEL", "/models/ball_rim.engine")  # already an engine: rebuild from the .pt
    monkeypatch.setenv("POSE_MODEL", "yolo11s-pose.pt")
    main(["engines", "--size", "1920x1080"])
    assert [c[0] for c in calls] == ["/models/ball_rim.pt", "yolo11s-pose.pt"]
    assert calls[0][1]["imgsz"] == [736, 1280] and calls[0][1]["quantize"] == 16 and calls[0][1]["format"] == "engine"
    out = capsys.readouterr().out
    assert "OBJECT_MODEL=/models/ball_rim.engine" in out and "POSE_MODEL=yolo11s-pose.engine" in out
