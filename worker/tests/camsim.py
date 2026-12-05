"""A pinhole camera standing on the court, for testing court alignment.

Court coordinates as in tracker.court: metres, origin on the floor under the basket, x to the
right facing the basket, y out towards half court, z up. The rim centre is at (0, 0, 3.05).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from tracker import court

RIM_H, RIM_R = 3.048, 0.2286


class Camera:
    def __init__(self, pos, target, f=1400.0, size=(1920, 1080), roll_deg=0.0):
        self.size, self.pos = size, np.array(pos, float)
        self.K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]])
        fwd = np.array(target, float) - self.pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd])  # world -> camera (x right, y down, z forward)
        r = math.radians(roll_deg)
        Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
        self.R = Rz @ R
        self.t = -self.R @ self.pos

    def project(self, p3) -> tuple[float, float] | None:
        c = self.R @ np.asarray(p3, float) + self.t
        if c[2] <= 0.1:
            return None
        u = self.K @ c
        return (u[0] / u[2], u[1] / u[2])

    def floor(self, x, y):
        return self.project((x, y, 0.0))

    def rim_box(self):
        pts = [self.project((RIM_R * math.cos(a), RIM_R * math.sin(a), RIM_H)) for a in np.linspace(0, 2 * math.pi, 36)]
        pts = np.array([p for p in pts if p is not None])
        return (*pts.min(axis=0), *pts.max(axis=0))

    def calibration(self, kind="hs", name="spot"):
        spec = court.COURTS[kind]
        pts = [self.floor(x, y) for x, y in court.paint_corners(spec)]
        return court.Calibration(name, kind, self.size, pts, tuple(map(float, self.rim_box())))

    def render(self, kind="hs", lane_lines=True, paint=(60, 110, 60), seed=0, distractors=True):
        """Blue court, green paint, white lines; a few unrelated white lines far off; a little noise."""
        cal = self.calibration(kind)
        w, h = self.size
        img = np.full((h, w, 3), (140, 80, 40), np.uint8)
        lane = [cal.to_image(x, y) for x, y in court.paint_corners(cal.spec)]
        if all(p is not None for p in lane) and paint is not None:
            cv2.fillPoly(img, [np.array(lane, np.int32)], paint)
        lines = court.court_lines(cal.spec)
        for i, line in enumerate(lines):
            if len(line) == 1 or (i == 1 and not lane_lines):
                continue
            dense = np.vstack([np.linspace(a, b, 60) for a, b in zip(line[:-1], line[1:])])
            pts = [cal.to_image(x, y) for x, y in dense]
            run = [p for p in pts if p is not None and -5e3 < p[0] < 5e3 and -5e3 < p[1] < 5e3]
            if len(run) > 1:
                cv2.polylines(img, [np.array(run, np.int32)], False, (240, 240, 240), 5, cv2.LINE_AA)
        if distractors:  # e.g. the next court's lines in the distance
            for k in range(3):
                y = 30 + 25 * k
                cv2.line(img, (0, y), (w, y + 15), (235, 235, 235), 3)
        rng = np.random.default_rng(seed)
        noise = rng.normal(0, 6, img.shape)
        return np.clip(img + noise, 0, 255).astype(np.uint8)


def floor_error(cal, cam, pts=((0, 1.5), (3, 4), (-4, 3), (5.5, 1), (0, 6.5), (-5, 0.5))) -> float:
    """Mean distance (m) between where `cal` and the true camera put floor points."""
    errs = []
    for x, y in pts:
        p = cam.floor(x, y)
        if p is None:
            continue
        errs.append(math.dist(cal.to_court(*p), (x, y)))
    return float(np.mean(errs))


# where the calibration was made: side of the court, beyond the arc, phone at chest height
HOME = dict(pos=(8.0, 7.5, 1.4), target=(0.5, 2.5, 0.2))
