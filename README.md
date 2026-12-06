# ShotLab

[![tests](https://github.com/Minkin12/ShotLab/actions/workflows/tests.yml/badge.svg)](https://github.com/Minkin12/ShotLab/actions/workflows/tests.yml)

Self-hosted basketball shot tracking. Record a shooting session on your phone, drop the video
into a folder, and ShotLab works out:

- every shot and whether it went in
- the ball's flight: launch and entry angle, release speed, arc height
- your form from body pose: elbow extension, set point, knee dip, rhythm, release height, lean, jump
- where you shot from: distance, zone, 2 or 3 (with a one-time court calibration)

Results go to Postgres and a web app (dashboard, session reports, clips, make/miss review) that
works on a phone. Everything runs on your own hardware.

```
phone ──upload──► VIDEO_DIR/incoming/ ──► tracker (GPU) ──► Postgres ──► web app
                                              └──► processed/, clips/, charts/, debug/
```

## Requirements

- Docker with the NVIDIA Container Toolkit (an NVIDIA GPU with 6 GB+; CPU works, slowly)
- A folder for videos, ideally a NAS share mounted on the host
- A ball + rim detection model (see below)

## Quick start

1. **Configure:** `cp .env.example .env`, then set at least `SHOTLAB_POSTGRES_PASSWORD` and `VIDEO_DIR`.
2. **Add a ball + rim model** as `models/ball_rim.pt`. Train one on a basketball dataset from
   [Roboflow Universe](https://universe.roboflow.com) (one with ball and rim/hoop classes, exported in YOLO format):
   ```bash
   yolo detect train model=yolo11s.pt data=path/to/data.yaml epochs=100 imgsz=960
   cp runs/detect/train/weights/best.pt models/ball_rim.pt
   ```
   Set `BALL_CLASSES` / `RIM_CLASSES` to the model's class names; the tracker lists them if they
   don't match. Adding 100–200 labeled frames from your own court is the biggest accuracy boost.
   The pose model downloads automatically.
3. **Start:** `docker compose up -d --build`
4. **Process a session:** copy a video into `VIDEO_DIR/incoming/`. When it's done, it moves to
   `processed/` (or to `failed/` with a `.log`). Moving a video back into `incoming/` re-processes it
   and replaces its data.
5. **Look at the results:** the web app at `http://<host>:8090`.

To check a video before trusting the numbers, make an annotated copy (`debug/<video>_debug.mp4`
shows the ball, rim, skeleton, fitted arc and each result):

```bash
docker compose run --rm --no-deps tracker process /videos/incoming/test.mov --debug --no-db
```

## Recording tips

- **Tripod**, with the whole rim and the shooter in view, and the paint and three-point line too if
  you want shot charts. Don't move the camera during a session.
- **1080p at 60 fps**, 1× lens, no zoom, exposure locked.
- A side-on view gives the truest angles. Other views are consistent from shot to shot, but inflated.

## Commands

All run as `docker compose run --rm --no-deps tracker <command>`.

| Command | What it does |
|---|---|
| `process VIDEO [--debug] [--no-db]` | process one video now (prints JSON with `--no-db`) |
| `eval [--details] [--export-crops]` | score every session that has a truth file (see Accuracy) |
| `court VIDEO [--points ...]` | court calibration for shot charts |
| `relocate [SESSION ...]` | place saved shots on the court again, with no re-processing |
| `chart [--all \| SESSION ...] [--since DATE]` | shot chart PNGs in `charts/` |
| `engines` | build TensorRT engines (see Speed) |
| `insights` | form on makes vs misses, with significance (also runs automatically) |
| `crops`, `score` | lower-level tools for the classifier and single-file scoring |

## Key settings

Everything is in `.env`; `.env.example` lists them all with comments.

| Setting | Default | Notes |
|---|---|---|
| `IMGSZ` | 960 | raise to 1280 for a small, far-away ball |
| `BALL_CONF` / `RIM_CONF` | 0.30 / 0.40 | detection thresholds |
| `SHOOTING_HAND` | auto | or `right` / `left` |
| `MAKE_TOLERANCE` | 0.6 | how close to the rim centre counts as a make (1.0 = rim edge) |
| `MAKE_CLASSIFIER` | off | path to a make/miss classifier, see below |
| `MAX_MAKE_EXIT_SPEED` | off | m/s; usually unnecessary once a classifier is in use |
| `POSE_FRAMES` | shots | `all` runs pose on every frame (slower) |
| `ANKLE_HEIGHT` | 0.12 | m, for shot locations; see Shot charts |
| `COURT` | match by rim | force one court calibration |

## Web app

`http://<host>:8090`, on a desktop or a phone:

| Page | What's there |
|---|---|
| **Overview** | make % by session, 2s and 3s, a shot chart, zones, make % by zone over time, by distance, consistency |
| **Sessions** | each session's report (vs your usual, streaks, zones, how it went by thirds, shot-by-shot form) and every shot's clip with **Make / Miss / Not a shot** buttons |
| **Shots** | every shot, filterable: makes, misses, suspect makes, shots your review changed, by zone |
| **Form** | which parts of your form differ on makes vs misses, and whether it's more than chance |
| **Accuracy** | how the tracker did on each session you reviewed |

Overview, Shots, Form and Accuracy have a time range (last 30 or 90 days, last year, all time, or
your own dates).

**Reviewing a session:** tap the wrong calls, then **Accept the rest** to mark the others as the
tracker called them. Add shots the tracker missed by time at the bottom. Once every shot is
labelled, the app writes `debug/<video>_truth.txt` and scores the session, the same as `tracker eval`.

**Form insights:** makes are compared only with misses from the same session at a similar distance,
because camera moves shift the measured angles and close shots go in more and are shot differently.
A plain makes-vs-misses comparison is fooled by both. p-values come from a permutation test within
those groups and are corrected for testing many metrics at once. A **Real difference** must also
point the same way in most sessions. It's a correlation, not proof of cause, but it's the thing to
look at.

It runs as its own small container (`worker/Dockerfile.web`: no GPU, no AI libraries), so it
starts in seconds and stays up while the tracker is busy. There's no login: keep it on your LAN or
Tailscale, and don't port-forward it.

## Accuracy: review sessions, train the classifier

**Review:** label a session's shots in the web app, or write what really happened to
`VIDEO_DIR/debug/<video name>_truth.txt` yourself: one `make` or `miss` per shot in order, or
`1:13.5 make` lines with timestamps. Then run:

```bash
docker compose run --rm --no-deps tracker eval --details
```

That scores every reviewed session from the saved results, with no re-processing, and fills the
**Accuracy** page. It also records each shot's real result, which every chart and stat uses. Flags such as `--classifier-threshold 0.6` or `--max-exit-speed off` try a setting on every
reviewed session before you put it in `.env`.

**Make/miss classifier (recommended):** from the side, a ball rattling out or dropping just behind the
rim can look like a make. A small image classifier, trained on clips of your own reviewed rim
crossings, fixes most of these:

```bash
docker compose run --rm --no-deps tracker eval --export-crops        # training images from reviewed sessions
docker compose run --rm --no-deps --entrypoint yolo tracker classify train \
  model=yolo11s-cls.pt hsv_h=0 hsv_s=0 data=/models/datasets/makecls_all \
  imgsz=224 epochs=50 batch=32 project=/models/runs name=makecls_all exist_ok=True
cp models/runs/makecls_all/weights/best.pt models/make_cls.pt
```

Then set `MAKE_CLASSIFIER=/models/make_cls.pt`, `MAKE_CLASSIFIER_THRESHOLD=0.7` and
`MAKE_CLASSIFIER_RESCUE=0.95`. Retrain as you review more sessions. Judge it only on sessions it
wasn't trained on (`eval` marks those): it's overconfident on its own training data.

## Shot charts

One-time setup per camera spot:

1. `docker compose run --rm --no-deps tracker court /videos/processed/<video> --name home`
2. Open `VIDEO_DIR/courts/home.html` in a browser. Click the 4 corners of the paint in the order shown,
   pick the court type (NBA, NCAA, high school or FIBA), and run the command the page gives you.
3. Check `courts/home_check.jpg`: the drawn court lines should sit on the real ones. The command
   also places the shots of every existing session.

Each session is **re-aligned automatically**. ShotLab works out where the camera is from that
video's court lines and the rim, so the tripod can move a metre or two and be re-aimed between
sessions. A session it can't verify gets no locations, with the reason in the log, rather than
wrong ones. Its check image is `debug/<video>_court.jpg`. Calibrate a genuinely different spot
separately.

Locations come from the shooter's feet just before the jump. Each shot keeps that position, so
after changing a calibration or `ANKLE_HEIGHT`, `tracker relocate` updates everything in seconds.
If shots taken from a known spot land consistently too far from the camera, raise `ANKLE_HEIGHT`.
If they land too close, lower it.

Output: `charts/<video>.png` and `charts/all.png`, a feet and zone marker in the debug video, and
the web app's 3PT %, 2PT %, zone and distance charts.

## Speed

- **Pose only around shots** (the default): pose runs in the 2.5 s before each shot, with the
  same results as running it on every frame.
- **TensorRT** (NVIDIA): typically 1.5–2× faster inference. Build the engines once, which takes a
  few minutes, then put the two lines it prints into `.env`:
  ```bash
  docker compose run --rm --no-deps tracker engines
  ```
  Rebuild after a driver, image or GPU change, or a different video resolution. Training always
  uses the `.pt` files. Build the image with `--build-arg TENSORRT=false` to leave TensorRT out (about 3 GB).

## What the numbers mean

Measurements are 2D, from the camera's view, so compare your makes with your misses rather than
with textbook values. The web app's Form page does exactly that.

- **Ball:** `launch_angle_deg`, `entry_angle_deg`, `release_speed_mps` (scaled by fitting gravity
  to the arc), `apex_above_rim_m`, and `rim_offset` (0 = through the centre, 1 = rim edge).
- **Form:** `release_elbow_angle` (180 = arm fully extended), `set_point_elbow_angle`,
  `min_knee_angle` (lower = deeper dip), `dip_to_release_ms`, `release_height_ratio` (wrist height
  at release ÷ head height), `torso_lean_deg` (+ = toward the rim), `jump_ratio`, and
  `form_confidence` (form data under 0.5 is ignored).
- **Location:** `shot_distance_m`, `zone` (paint; left/right baseline and wing 2; top 2;
  left/right corner and wing 3; top 3) and `is_three`.

## Development

```bash
cd worker && pip install -r requirements.txt -r requirements-web.txt pytest httpx
PYTHONPATH=. pytest tests
```

The tests use synthetic shots, a simulated camera on a court, and generated videos, so they
need no GPU or real footage. The web app's tests also need an empty scratch Postgres database:
set `TEST_DATABASE_URL` (they're skipped otherwise).

Code layout: `worker/tracker/` is the tracker (detection, shots, form, court, scoring) and
`worker/tracker/web/` is the web app (FastAPI routes, Jinja templates in `templates/`, CSS and
JavaScript in `static/`, database queries in `queries.py`). Run the app locally with
`python -m tracker.web --port 8000`.

Note: `ultralytics` is AGPL-3.0. Check the license of any dataset or model weights you use.
