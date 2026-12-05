# Shot Tracker

A self-hosted basketball shot tracker. You put a video of a shooting session into a folder on your NAS. The worker then:

- detects every shot and whether it went in (the "make/miss" result)
- measures the ball's flight: launch angle, entry angle, release speed and how high the arc goes
- analyzes your shooting form from body pose: elbow extension, set point, knee dip, rhythm, release height, lean and jump
- cuts a short clip of each shot (optional)
- saves everything to Postgres, which feeds a Grafana dashboard you can view over time

All processing happens on your own hardware. Nothing goes to the cloud.

```
phone / GoPro / PoE cam
        │  upload
        ▼
NAS: basketball/incoming/  ──►  tracker (GPU)  ──►  Postgres  ──►  Grafana :3000
                                   │
                                   └──► clips/<session>/003_make.mp4, processed/, debug/
```

---

## 1. Get a ball + rim detection model

The pose model (`yolo11s-pose.pt`) downloads automatically. You need to supply the **ball and rim** model yourself. It goes in `models/ball_rim.pt`.

**Option A: train your own (recommended, about an hour of mostly waiting)**

1. Download a basketball dataset from [Roboflow Universe](https://universe.roboflow.com) (search "basketball hoop"). Pick one with both a ball class and a rim/hoop class, and export it in **YOLO** format.
2. Train it on your GPU:
   ```bash
   pip install ultralytics
   yolo detect train model=yolo11s.pt data=path/to/data.yaml epochs=100 imgsz=960
   cp runs/detect/train/weights/best.pt models/ball_rim.pt
   ```
3. **The biggest accuracy boost:** record one session on *your* court, grab 100–200 frames from it (`ffmpeg -i session.mp4 -vf fps=2 frames/%04d.jpg`), label them in Roboflow or Label Studio, and fine-tune `best.pt` on them. Your lighting, rim and background will then be in the training data.

**Option B: use existing weights.** Several open-source shot detector repos publish a trained `best.pt`. Check each one's license before using it.

Whichever you use, set `BALL_CLASSES` / `RIM_CLASSES` in `.env` to match the model's class names (case doesn't matter). The worker refuses to start if they don't match, and its error message lists the classes the model actually has.

## 2. Camera placement

The camera position matters more than anything else here.

- **Side-on.** Put the camera roughly perpendicular to the line from you to the rim, far enough back that **both you and the rim** are in the frame. Form angles and launch angles are only real angles from this view. At other views they're still consistent from shot to shot, but inflated.
- **60 fps, 1080p** if your camera supports it. 30 fps works, but release detection gets coarser.
- **Tripod, not handheld.** The rim should stay still in the frame.
- Lock the exposure on a phone so the image doesn't pulse when you walk through bright spots.
- Moving the camera between sessions is fine. Moving it *during* a session isn't.

## 3. Run it

Requirements: Docker, plus the NVIDIA Container Toolkit for the GPU (see `docker-compose.yml` for running CPU-only).

```bash
cp .env.example .env        # set POSTGRES_PASSWORD and VIDEO_DIR at minimum
mkdir -p models && cp /path/to/best.pt models/ball_rim.pt
docker compose up -d --build
```

Open Grafana at `http://<server>:3000` (user `admin`, password `GRAFANA_ADMIN_PASSWORD`). The **Shot Tracker** dashboard is the home page.

### Day to day

Copy a session video into `VIDEO_DIR/incoming/`. The worker checks that folder every `POLL_SECONDS`. It waits until the file has finished uploading, processes it, then moves it to `processed/`. If processing fails, the video goes to `failed/` along with a `.log` file.

Re-processing a file (moving it back into `incoming/`) replaces that session's data, so it's safe to tune settings and run it again.

### Test a single video first

```bash
docker compose run --rm tracker process /videos/incoming/test.mp4 --debug --no-db
```

This prints every detected shot as JSON and writes `debug/test_debug.mp4`. That copy has the ball, rim, skeleton, release point and running tally drawn on it. Watch it before trusting the numbers.

## 4. Tuning

| Symptom | Fix |
|---|---|
| Ball missed when it's small or far away | Raise `IMGSZ` (1280), lower `BALL_CONF`, or fine-tune on your court |
| Rim-out shots counted as makes / swishes counted as misses | Adjust `MAKE_TOLERANCE` (default 0.7, where 1.0 = rim edge). Check the `rim_offset` column for borderline shots |
| Passes or rebounds that go above the rim counted as shots | Raise `SHOT_COOLDOWN_S`, or move the camera so the rim is near the edge of the frame |
| Wrong hand detected | Set `SHOOTING_HAND=right` or `left` |
| Form metrics empty | The pose wasn't visible enough. Check `form_confidence` and move the camera closer or side-on |

### Checking accuracy: `tracker eval`

Upload right after a session; review it whenever you like:

1. Write what really happened to `debug/<video name>_truth.txt` (for `form_shooting_2026-11-27_1217.mov`
   that's `form_shooting_2026-11-27_1217_truth.txt`). One `make`/`miss` per shot, in order, or
   `1:13.5 make` lines with times - same formats as `score`.
2. Run:
   ```bash
   docker compose run --rm --no-deps tracker eval
   ```

That scores every session that has a truth file, from what the watcher saved - nothing is
re-processed - and prints one table, plus an "honest" total over sessions the classifier
wasn't trained on. Scores and each shot's real result (`shots.truth_made`) go to the database
for the Grafana **Accuracy** panel; the app's own make/miss is never changed.

| Option | What it does |
|---|---|
| `--details` | also lists each session's problem shots |
| `--export-crops` | (re-)exports classifier training images for sessions with a new or corrected truth file; then retrain (7b) |
| `--max-exit-speed off`, `--classifier-threshold 0.6`, `--rescue 0.95`, `--make-tolerance 0.5` | try a setting on every reviewed session before putting it in `.env` |
| `IMG_6208 shoot_around` | only these sessions |
| `--no-save` | don't write to the database |

Results are re-scored with your current `.env`. Values measured during processing (arc,
`rim_offset`, the classifier's `make_prob`) are whatever the code and model were then -
re-process a session (move it back to `incoming/`) to refresh them, then run `eval` again.
The watcher saves each session's ball tracks to `debug/<video>_tracks.json`
(`SAVE_TRACKS=true`), which `--export-crops` needs.

## 5. What the numbers mean

These are all 2D measurements from the camera's point of view. Compare **your makes with your misses** rather than with textbook numbers. The "Form: makes vs misses" table on the dashboard shows exactly that.

**Ball flight**

| Column | Meaning |
|---|---|
| `launch_angle_deg` | Angle the ball leaves your hand at. Around 45–55° is typical for jump shots |
| `entry_angle_deg` | Angle the ball comes down into the rim at. Steeper gives a bigger target |
| `release_speed_mps` | Ball speed at release. The scale comes from fitting gravity to the arc |
| `apex_above_rim_m` | How high the arc peaks above the rim |
| `rim_offset` | Where the ball crossed the rim plane: 0 = center, 1 = edge |

**Form (pose)**

| Column | Meaning |
|---|---|
| `release_elbow_angle` | Shoulder-elbow-wrist angle at release (180 = arm fully extended) |
| `set_point_elbow_angle` | Tightest elbow angle with the ball above your shoulder before you release |
| `min_knee_angle` | Deepest knee bend in the second before release. Lower means a deeper dip |
| `dip_to_release_ms` | Time from your deepest dip to release. Shows your rhythm |
| `release_height_ratio` | Wrist height at release ÷ head height. Above 1 means you released above your head |
| `torso_lean_deg` | Torso tilt at release: + = toward the rim, − = fading away |
| `jump_ratio` | How far your ankles lifted at release ÷ your height. 0 = set shot |
| `form_confidence` | Pose keypoint confidence. The dashboard ignores form data below 0.5 |

**How release is detected:** the release is the last frame where your shooting wrist is within about one ball-width of the ball before the ball rises above the rim. If no pose is detected, it's estimated from the ball's arc instead: the worker extends the fitted arc backward until the points stop matching it.

## 6. Dashboard

- **Top row:** attempts, makes, FG%, average launch angle, average release elbow angle, number of sessions
- **FG % by session**, and **consistency by session** (the spread of launch angle and elbow angle within each session; lower = more repeatable)
- **Form: makes vs misses:** every metric averaged separately for makes and misses
- **Make % by launch angle / elbow angle / knee bend:** shows your best range for each
- **Fatigue check:** metrics shot by shot. Zoom into one session to see whether your legs or arc drop off as you tire
- **Shots:** every shot, with a link to its clip

Clips are stored under `VIDEO_DIR/clips/`. If you also point Jellyfin at that folder, you get a highlight library.

## 7. Tagging shots

The `shots.tags` column is there for tagging by hand, for example:

```sql
UPDATE shots SET tags = '{free-throw}' WHERE session_id = 12;
```

You can then filter any dashboard panel with `AND 'free-throw' = ANY(tags)`.

## 7b. Make/miss classifier (optional)

From the side, a ball rattling out or dropping just behind the rim can look like a make.
A small image classifier fixes most of these: it looks at the rim just before and after
the ball's final crossing (the net snapping on a make is the strongest clue).

1. Mark sessions by hand (`truth.txt`, same formats as `score`) and process them with `--dump-tracks`.
2. Export training images, one session held out for validation:
   ```bash
   docker compose run --rm --no-deps tracker crops /videos/processed/<video> \
     /videos/debug/<video>_tracks.json /videos/debug/<video>_truth.txt --out /models/datasets/makecls --split train --preview
   ```
3. Train: `yolo classify train model=yolo11n-cls.pt data=/models/datasets/makecls imgsz=224 epochs=50 batch=32`
4. Copy `best.pt` to `models/make_cls.pt` and set `MAKE_CLASSIFIER=/models/make_cls.pt` in `.env`.

Every shot then gets `make_prob`; a make whose p(miss) is above `MAKE_CLASSIFIER_THRESHOLD`
(default 0.8) is scored a miss and logged.

**Rescue (optional):** with `MAKE_CLASSIFIER_RESCUE=0.95`, a miss whose `rim_offset` is at most
`MAKE_CLASSIFIER_RESCUE_OFFSET` (default 0.9) is scored a make when `make_prob` is at least
0.95. That covers near-misses just outside `MAKE_TOLERANCE`, and makes the exit-speed rule
overruled (a fast "exit" is sometimes the tracker jumping to a hand or another ball under the
rim). Clear misses are never changed.

**Trying settings without re-processing:** `score` can replay the classifier from the saved
`make_prob`:

```bash
docker compose run --rm --no-deps tracker score /videos/debug/<results>.json /videos/debug/<truth>.txt \
  --classifier-threshold 0.4 --rescue 0.95
```

Replaying starts again from the geometry, so `--make-tolerance` and `--max-exit-speed` default
to 0.6 and 3.0; pass them if your `.env` differs. Only trust the numbers on a session the model
**wasn't trained on** - on its own training sessions the classifier is overconfident.

Retrain as you mark more sessions.

## 7c. Shot charts

ShotLab can map where each shot was taken from (your feet just before you went up), giving
distance, zone (paint, left/right baseline and wing 2, top 2, corner/wing/top 3) and 2 or 3.
It needs a one-time **court calibration per camera spot**:

1. Write the setup page from a video taken at that spot:
   ```bash
   docker compose run --rm --no-deps tracker court /videos/processed/<video>.mov --name home_court
   ```
   (`--at 10` takes the frame from 10 s in, if you're standing in front of the paint at 3 s.)
2. Open `courts/home_court.html` from the NAS share in a browser. Click the 4 corners of the
   paint in the order shown, pick the court type (NBA, NCAA, high school, FIBA - they differ in
   lane width and three-point distance), and copy the command it shows.
3. Run that command. It saves `courts/home_court.json` and `courts/home_court_check.jpg`:
   the court lines drawn back onto the frame. If they sit on the real lines, you're set.

The camera doesn't have to be in exactly the same place each time. Every session is
**re-aligned automatically**: ShotLab works out where the camera is now - its position, aim and
zoom - from the court lines in that session's video and the rim (the hoop is 3.05 m above the
basket's floor point, so it has to land on the detected rim). In tests with the tripod moved up to
about 2 m and re-aimed, shot positions stayed within about 5-10 cm (up to ~20 cm on the far side).
Each session gets a check image, `debug/<video>_court.jpg`.

It only accepts a fit it can verify: each line family (baseline, lane, free-throw circle, three-point
line) has to sit on the paint, the white lines near the court have to be explained by it, and the
hoop has to land on the rim. Otherwise that session gets **no locations rather than wrong ones**,
and the log says why. A genuinely different spot (the other side of the court, another court) needs
its own calibration. Keep the same lens (1x) and don't zoom. `COURT=<name>` forces a calibration
even when it can't be checked.

**Adding or fixing a calibration never needs re-processing.** Each shot keeps where your feet were in
the picture; `tracker court ... --points` re-places every session's shots with the new calibration
straight away (a few seconds each), and you can run it yourself any time:

```bash
docker compose run --rm --no-deps tracker relocate                     # every session
docker compose run --rm --no-deps tracker relocate shoot_around_2026-12-01_1217
```

After that, each processed session gets a chart in `charts/<video>.png`, `charts/all.png` is
updated, the debug video marks your feet and zone, and Grafana gets **3PT %**, **2PT %**,
**Make % by distance** and **By zone**. Those panels use your reviewed make/miss where a
session has a truth file.

```bash
docker compose run --rm --no-deps tracker chart                       # charts/all.png
docker compose run --rm --no-deps tracker chart --since 2026-12-01    # one period
docker compose run --rm --no-deps tracker chart shoot_around_2026-12-01_1217   # one session
```

Sessions processed before this version don't have feet positions saved, so `relocate` can't place
them: move those back to `incoming/` once (then run `tracker eval` again for their scores).

## 7d. Speed

**Pose only around shots** (default, `POSE_FRAMES=shots`): ball and rim are detected on every
frame, then pose only runs in the `POSE_BEFORE_S` (2.5) seconds before each shot goes up - all
the form, release and shot-location code uses. Results are identical to running pose on every
frame; the debug video just shows the skeleton only near shots. `POSE_FRAMES=all` goes back.

**TensorRT** (NVIDIA only): compiles both models for your GPU, typically 1.5-2x faster inference.
The image includes TensorRT (build with `--build-arg TENSORRT=false` to skip it). Build the
engines once - a few minutes - then point `.env` at them:

```bash
docker compose run --rm --no-deps tracker engines          # uses the newest video's frame size
# put the two printed lines in .env (OBJECT_MODEL=..., POSE_MODEL=...), then
docker compose up -d tracker
```

An engine only works on the GPU, driver/TensorRT version and frame size it was built for:
re-run `tracker engines` after a driver or image update, a new GPU, or a different video
resolution or orientation (the tracker warns when the size doesn't match). Keep the `.pt` files
- they're the source - and don't commit `.engine` files.

## 8. Ideas for later

- **Shot chart:** map court lines to pixel positions (a homography) to plot where each shot came from and get percentages by zone.
- **Live mode:** read an RTSP stream from a PoE camera and push makes and misses to a tablet or e-ink display as you shoot.
- **Swish vs. rim:** check whether the ball's path stays clean after the crossing to separate swishes from rim-ins.

## Development

The analysis code (`shots.py`, `form.py`) only needs numpy, so you can test it without a GPU or video:

```bash
cd worker && pip install numpy pytest && PYTHONPATH=. pytest tests
```

The tests generate synthetic shots (a ballistic ball flight and a shooter with a knee dip) and check make/miss, launch angle, release speed, release frame, hand detection and knee bend. They also add realistic detection noise and dropped frames.

Note: `ultralytics` is licensed AGPL-3.0. That's fine for a personal homelab project.
