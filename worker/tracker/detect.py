"""Per-frame detection: ball + rim (custom YOLO model) and shooter pose (YOLO pose).

Two passes by default (POSE_FRAMES=shots): ball + rim on every frame, then pose
only in the POSE_BEFORE_S seconds before each shot goes up - everything the form,
release and shot-location code looks at. POSE_FRAMES=all runs pose on every frame
in one pass (old behaviour; the debug video then shows the skeleton throughout).

Either model can be a TensorRT engine (.engine, built with `tracker engines`).
"""
from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .frames import Box, FrameData, Pose, VideoInfo

log = logging.getLogger(__name__)


def video_info(path: str) -> VideoInfo:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {path}")
    info = VideoInfo(
        path=path,
        fps=cap.get(cv2.CAP_PROP_FPS) or 30.0,
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    cap.release()
    return info


def inference_shape(width: int, height: int, imgsz: int, stride: int = 32) -> tuple[int, int]:
    """(h, w) the models see a width x height frame as at IMGSZ: the long side scaled to
    imgsz, both rounded up to the stride. 1920x1080 at 1280 -> (736, 1280)."""
    s = imgsz / max(width, height)
    return (math.ceil(height * s / stride) * stride, math.ceil(width * s / stride) * stride)


def engine_imgsz(path: str | Path) -> tuple[int, int] | None:
    """Input (h, w) a TensorRT engine exported by Ultralytics was built for (from its metadata)."""
    try:
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(4), byteorder="little", signed=True)
            if not 0 < n < 1_000_000:
                return None
            meta = json.loads(f.read(n).decode("utf-8"))
        sz = meta.get("imgsz")
        if isinstance(sz, int):
            return (sz, sz)
        return (int(sz[0]), int(sz[1])) if sz else None
    except (OSError, ValueError, UnicodeDecodeError, TypeError, IndexError):
        return None


def merge_windows(wins: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for lo, hi in sorted(wins):
        if out and lo <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def pose_windows(frames: list[FrameData], fps: float, cfg: Config) -> list[tuple[int, int]]:
    """Frame ranges that need pose: POSE_BEFORE_S before each shot goes up (shooting hand,
    release, the load before it and where the feet were) to just after."""
    from .shots import detect_shots

    lg = logging.getLogger("tracker.shots")
    level = lg.level
    lg.setLevel(logging.WARNING)  # the real analysis logs these shots later
    try:
        shots = detect_shots(frames, fps, cfg)
    finally:
        lg.setLevel(level)
    before, after = int(cfg.pose_before_s * fps), int(0.1 * fps)
    return merge_windows([(max(0, s.up_frame - before), s.up_frame + after) for s in shots])


class Detector:
    def __init__(self, cfg: Config):
        from ultralytics import YOLO  # heavy import, keep it local

        self.cfg = cfg
        self.obj = YOLO(cfg.object_model)
        self.pose = YOLO(cfg.pose_model)
        names = {int(k): v.lower() for k, v in self.obj.names.items()}
        self.ball_ids = {i for i, n in names.items() if n in cfg.ball_classes}
        self.rim_ids = {i for i, n in names.items() if n in cfg.rim_classes}
        if not self.ball_ids or not self.rim_ids:
            raise RuntimeError(
                f"object model classes {names} don't match BALL_CLASSES={cfg.ball_classes} "
                f"/ RIM_CLASSES={cfg.rim_classes}"
            )
        log.info("ball classes %s, rim classes %s", self.ball_ids, self.rim_ids)
        self.half = cfg.half and str(cfg.device).lower() != "cpu"
        # Ultralytics >= 8.4.80 replaced half=True with quantize=16 (FP16). Engines have their
        # precision built in.
        fp16 = {"quantize": 16} if self.half else {}
        self.engines = {m: engine_imgsz(m) for m in (cfg.object_model, cfg.pose_model) if str(m).endswith(".engine")}
        self.obj_precision = {} if cfg.object_model in self.engines else fp16
        self.pose_precision = {} if cfg.pose_model in self.engines else fp16
        for m, shape in self.engines.items():
            log.info("TensorRT engine %s (input %s)", m, f"{shape[1]}x{shape[0]}" if shape else "size unknown")
        log.info("inference: device=%s imgsz=%d fp16=%s pose=%s", cfg.device, cfg.imgsz, self.half,
                 "around shots" if cfg.pose_frames != "all" else "every frame")

    def check_engines(self, info: VideoInfo) -> None:
        """Warn if an engine was built for a different frame shape than this video's."""
        want = inference_shape(info.width, info.height, self.cfg.imgsz)
        for m, shape in self.engines.items():
            if shape and tuple(shape) != want:
                log.warning(
                    "%s was built for %dx%d input but this %dx%d video needs %dx%d at IMGSZ=%d - "
                    "results will be worse; re-run `tracker engines` for this video size",
                    m, shape[1], shape[0], info.width, info.height, want[1], want[0], self.cfg.imgsz,
                )

    def run(
        self, path: str, progress: Callable[[int, int], None] | None = None
    ) -> tuple[VideoInfo, list[FrameData]]:
        info = video_info(path)
        self.check_engines(info)
        if self.cfg.pose_frames == "all":
            return self._single_pass(path, info, progress)
        frames = self._object_pass(path, info, progress)
        info.frame_count = len(frames)
        windows = pose_windows(frames, info.fps, self.cfg)
        n = self._pose_pass(path, frames, windows, progress)
        log.info("pose on %d of %d frames (%d windows around shots)", n, len(frames), len(windows))
        return info, frames

    def _object_pass(self, path: str, info: VideoInfo, progress) -> list[FrameData]:
        cap = cv2.VideoCapture(path)
        frames: list[FrameData] = []
        last_ball: Box | None = None
        while True:
            ok, img = cap.read()
            if not ok:
                break
            fd = FrameData(idx=len(frames), t=len(frames) / info.fps)
            fd.ball, fd.rim = self._objects(img, last_ball)
            if fd.ball is not None:
                last_ball = fd.ball
            frames.append(fd)
            if progress and len(frames) % 300 == 0:
                progress(len(frames), info.frame_count)
        cap.release()
        return frames

    def _pose_pass(self, path: str, frames: list[FrameData], windows: list[tuple[int, int]], progress) -> int:
        """Second pass: decode again, but only run pose (and only convert frames) inside the windows."""
        if not windows:
            return 0
        cap = cv2.VideoCapture(path)
        wi, n, last_ball, end = 0, 0, None, windows[-1][1]
        for f in frames:
            if f.idx > end:
                break  # nothing needed after the last shot
            while windows[wi][1] < f.idx:
                wi += 1
            inside = windows[wi][0] <= f.idx
            if inside:
                ok, img = cap.read()
            else:
                ok, img = cap.grab(), None  # decode only
            if not ok:
                break
            if inside:
                f.pose = self._shooter(img, f.ball or last_ball)
                n += 1
                if progress and n % 300 == 0:
                    progress(n, sum(hi - lo + 1 for lo, hi in windows))
            if f.ball is not None:
                last_ball = f.ball
        cap.release()
        return n

    def _single_pass(self, path: str, info: VideoInfo, progress) -> tuple[VideoInfo, list[FrameData]]:
        cap = cv2.VideoCapture(path)
        frames: list[FrameData] = []
        idx = 0
        last_ball: Box | None = None
        while True:
            ok, img = cap.read()
            if not ok:
                break
            fd = FrameData(idx=idx, t=idx / info.fps)
            fd.ball, fd.rim = self._objects(img, last_ball)
            fd.pose = self._shooter(img, fd.ball or last_ball)
            if fd.ball is not None:
                last_ball = fd.ball
            frames.append(fd)
            idx += 1
            if progress and idx % 300 == 0:
                progress(idx, info.frame_count)
        cap.release()
        info.frame_count = idx
        return info, frames

    def _objects(self, img: np.ndarray, last_ball: Box | None) -> tuple[Box | None, Box | None]:
        cfg = self.cfg
        r = self.obj.predict(
            img, conf=min(cfg.ball_conf, cfg.rim_conf), imgsz=cfg.imgsz, device=cfg.device,
            verbose=False, **self.obj_precision,
        )[0]
        balls, rims = [], []
        for (x1, y1, x2, y2), c, k in zip(
            r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()
        ):
            b = Box(x1, y1, x2, y2, c)
            if int(k) in self.ball_ids and c >= cfg.ball_conf:
                balls.append(b)
            elif int(k) in self.rim_ids and c >= cfg.rim_conf:
                rims.append(b)
        rim = max(rims, key=lambda b: b.conf) if rims else None
        if not balls:
            return None, rim
        if last_ball is None or len(balls) == 1:
            return max(balls, key=lambda b: b.conf), rim
        # several balls on court: follow the one nearest the last position
        return min(balls, key=lambda b: math.hypot(b.cx - last_ball.cx, b.cy - last_ball.cy)), rim

    def _shooter(self, img: np.ndarray, ball: Box | None) -> Pose | None:
        cfg = self.cfg
        r = self.pose.predict(
            img, conf=cfg.pose_conf, imgsz=cfg.imgsz, device=cfg.device, verbose=False, **self.pose_precision
        )[0]
        if r.keypoints is None or len(r.boxes) == 0:
            return None
        kpts = r.keypoints.data.cpu().numpy()  # (n, 17, 3)
        boxes = [Box(*b, c) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        if ball is None:
            i = max(range(len(boxes)), key=lambda j: boxes[j].w * boxes[j].h)
        else:
            # the person whose wrist is closest to the ball
            def wrist_dist(j: int) -> float:
                ds = [
                    math.hypot(kpts[j][w][0] - ball.cx, kpts[j][w][1] - ball.cy)
                    for w in (9, 10)
                    if kpts[j][w][2] > 0.3
                ]
                return min(ds) if ds else math.inf

            i = min(range(len(boxes)), key=wrist_dist)
            if wrist_dist(i) == math.inf:
                i = max(range(len(boxes)), key=lambda j: boxes[j].w * boxes[j].h)
        return Pose(kpts=kpts[i], box=boxes[i])
