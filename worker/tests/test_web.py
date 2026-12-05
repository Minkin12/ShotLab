"""Review app, end to end against a real Postgres.

Set TEST_DATABASE_URL to an empty scratch database (its tables are wiped), e.g.
  TEST_DATABASE_URL=postgresql://shots@/shots?host=/tmp/pgsock&port=5434
"""
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone

import pytest

DSN = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="set TEST_DATABASE_URL to run the review app tests")

SCHEMA = os.path.join(os.path.dirname(__file__), "..", "..", "db", "init", "01_schema.sql")


def _seed(cfg, n_sessions=3, shots=24, clip=None):
    import numpy as np
    import psycopg

    from tracker.db import save_session
    from tracker.frames import VideoInfo

    rng = np.random.default_rng(0)
    with psycopg.connect(DSN) as conn:
        conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
        conn.execute(open(SCHEMA).read())
    ids = []
    for k in range(n_sessions):
        rows = []
        for n in range(1, shots + 1):
            made = bool(rng.random() < 0.5)
            dist = float(rng.uniform(1, 7))
            rel = None
            if clip and k == 0:
                rel = f"clips/s{k}/{n:03d}_{'make' if made else 'miss'}.mp4"
                (cfg.video_root / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(clip, cfg.video_root / rel)
            rows.append({
                "shot_number": n, "video_offset_s": 10.0 * n, "made": made, "rim_offset": 0.1 if made else 2.0,
                "make_prob": 0.9 if made else 0.1, "launch_angle_deg": 50.0 + rng.normal(0, 2),
                "release_elbow_angle": 160 + (5 if made else 0) + rng.normal(0, 3), "form_confidence": 0.9,
                "min_knee_angle": 120 + rng.normal(0, 5), "release_speed_mps": 7.0 + rng.normal(0, 0.3),
                "shot_distance_m": dist, "zone": "top 2" if dist < 5 else "top 3", "is_three": dist >= 5,
                "court_x_m": 0.0, "court_y_m": dist, "clip_path": rel,
            })
        info = VideoInfo(f"s{k}.mov", 30.0, 30 * 10 * (shots + 2), 1920, 1080)
        ids.append(save_session(DSN, info, f"s{k}.mov", datetime(2026, 12, 1 + k, 18, tzinfo=timezone.utc), rows))
    return ids


@pytest.fixture
def setup(tmp_path):
    from fastapi.testclient import TestClient

    from tracker.config import Config
    from tracker.web import create_app

    cfg = Config()
    cfg.video_root = tmp_path
    cfg.database_url = DSN
    cfg.make_classifier = None
    cfg.debug.mkdir()
    clip = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=30",
                    "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(clip)],
                   check=True)
    ids = _seed(cfg, clip=clip)
    app = create_app(cfg)
    app.state.ctx.refresher.delay = 0.0
    return TestClient(app), cfg, ids


def test_pages_render(setup):
    client, cfg, ids = setup
    r = client.get("/sessions")
    assert r.status_code == 200 and "s0" in r.text and "to review" in r.text
    r = client.get(f"/sessions/{ids[0]}")
    assert r.status_code == 200 and "0/24 reviewed" in r.text and "Compared with your usual" in r.text
    assert 'id="shot-24"' in r.text and "/media/clips/s0/" in r.text
    assert client.get("/form").status_code == 200
    assert client.get("/sessions/99999").status_code == 404


def test_clip_range_request(setup):
    client, cfg, ids = setup
    import re

    url = re.search(r'src="(/media/clips/[^"#]+)', client.get(f"/sessions/{ids[0]}").text).group(1)
    full = client.get(url)
    assert full.status_code == 200 and full.headers["content-type"] == "video/mp4"
    part = client.get(url, headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100
    assert client.get("/media/../src.mp4").status_code == 404
    assert client.get("/media/debug/x").status_code == 404


def test_shot_link_redirects(setup):
    client, cfg, ids = setup
    import psycopg

    with psycopg.connect(DSN) as conn:
        sid = conn.execute("SELECT id FROM shots WHERE session_id = %s AND shot_number = 5", (ids[1],)).fetchone()[0]
    r = client.get(f"/shots/{sid}", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == f"/sessions/{ids[1]}#shot-5"


def test_review_flow_writes_truth_and_scores(setup):
    import psycopg

    from tracker.review import HEADER
    from tracker.score import parse_truth

    client, cfg, ids = setup
    sid = ids[0]
    api = f"/api/sessions/{sid}"
    with psycopg.connect(DSN) as conn:
        made = dict(conn.execute("SELECT shot_number, made FROM shots WHERE session_id = %s", (sid,)).fetchall())
    flip = 3
    s = client.post(f"{api}/shots/{flip}", json={"label": "miss" if made[flip] else "make"}).json()
    assert s["done"] == 1 and not s["complete"]
    assert (cfg.debug / "s0_review.json").exists() and not (cfg.debug / "s0_truth.txt").exists()
    with psycopg.connect(DSN) as conn:  # the review shows in charts and stats straight away
        assert conn.execute("SELECT truth_made FROM shots WHERE session_id = %s AND shot_number = %s",
                            (sid, flip)).fetchone()[0] == (not made[flip])
    s = client.post(f"{api}/shots/7", json={"label": "none"}).json()
    assert client.post(f"{api}/shots/1", json={"label": "bogus"}).status_code == 400
    s = client.post(f"{api}/missed", json={"time": "4:15.5", "made": True}).json()
    assert "4:15" in s["added_html"] and "b-make" in s["added_html"] and 'data-t="255.5"' in s["added_html"]
    assert client.post(f"{api}/missed", json={"time": "99:00", "made": True}).status_code == 400

    s = client.post(f"{api}/accept").json()
    assert s["complete"] and s["done"] == 24
    truth = (cfg.debug / "s0_truth.txt").read_text()
    assert truth.startswith(HEADER)
    shots = parse_truth(truth)
    assert len(shots) == 24 and all(t.t is not None for t in shots)  # 23 detected real shots + 1 missed
    assert "Tracker accuracy: 22/23" in s["score_html"]  # the flipped one is the only wrong call
    assert "1 shot(s) it didn't see, 1 detection(s) that weren't shots" in " ".join(s["score_html"].split())
    with psycopg.connect(DSN) as conn:
        sc = conn.execute("SELECT correct, paired, extra, missed FROM session_scores WHERE session_id = %s",
                          (sid,)).fetchone()
        assert sc == (22, 23, 1, 1)
        assert conn.execute("SELECT truth_made FROM shots WHERE session_id = %s AND shot_number = 7",
                            (sid,)).fetchone()[0] is None
    # the page now counts the review: 23 real shots
    page = client.get(f"/sessions/{sid}").text
    assert "24/24 reviewed" in page and "/23<" in page
    assert "reviewed" in client.get("/sessions").text

    # insights + charts are refreshed in the background
    import time

    for _ in range(50):
        with psycopg.connect(DSN) as conn:
            if conn.execute("SELECT count(*) FROM form_insights").fetchone()[0]:
                break
        time.sleep(0.2)
    assert "Elbow at release" in client.get("/form").text
    assert (cfg.charts / "s0.png").exists()


def test_review_survives_reprocessing(setup):
    """Labels are keyed by time, so a re-processed session (new ids, maybe renumbered) keeps them."""
    client, cfg, ids = setup
    api = f"/api/sessions/{ids[0]}"
    client.post(f"{api}/shots/2", json={"label": "none"})
    client.post(f"{api}/accept")
    import psycopg

    with psycopg.connect(DSN) as conn:  # renumber: as if a new shot was found at the start
        conn.execute("UPDATE shots SET shot_number = shot_number + 100 WHERE session_id = %s", (ids[0],))
    s = client.post(f"{api}/shots/103", json={"label": "make"}).json()  # old #3
    assert s["complete"] and s["labels"]["102"] == "none"


def test_hand_written_truth_file_is_loaded_and_backed_up(setup):
    client, cfg, ids = setup
    import psycopg

    with psycopg.connect(DSN) as conn:
        made = [m for (m,) in conn.execute("SELECT made FROM shots WHERE session_id = %s ORDER BY shot_number",
                                           (ids[1],))]
    hand = " ".join("make" if m else "miss" for m in made)
    (cfg.debug / "s1_truth.txt").write_text(hand + "\n")
    page = client.get(f"/sessions/{ids[1]}").text
    assert "Labels loaded from your truth file" in page and "24/24 reviewed" in page
    client.post(f"/api/sessions/{ids[1]}/shots/1", json={"label": "miss" if made[0] else "make"})
    assert (cfg.debug / "s1_truth.txt.bak").read_text().strip() == hand


def test_dashboard_pages(setup):
    client, cfg, ids = setup
    for path in ("/", "/?range=all", "/?range=custom&from=2026-12-02&to=2026-12-02", "/?range=bogus",
                 "/shots", "/shots?show=suspect", "/shots?show=changed&zone=top%203", "/shots?show=misses&range=all",
                 "/form?range=all", "/accuracy"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert "<svg" in r.text or path.startswith(("/shots", "/accuracy")), path
    home = client.get("/?range=all").text
    assert "Make % by session" in home and "72/72" not in home  # tiles show makes/attempts
    one_day = client.get("/?range=custom&from=2026-12-02&to=2026-12-02").text
    assert '<div class="v">1</div>' in one_day  # one session in that range
    chart = client.get("/chart.png?range=all")
    assert chart.status_code == 200 and chart.headers["content-type"] == "image/png"
    assert client.get("/review/sessions", follow_redirects=False).headers["location"] == "/sessions"


def test_shots_filter_and_accuracy_after_review(setup):
    client, cfg, ids = setup
    api = f"/api/sessions/{ids[0]}"
    s = client.get("/shots?range=all&show=makes").text
    n_makes = s.count('b-make">make')
    client.post(f"{api}/shots/1", json={"label": "none"})
    client.post(f"{api}/accept")
    changed = client.get("/shots?range=all&show=changed").text
    assert "No shots match" in changed
    acc = client.get("/accuracy").text
    assert "s0" in acc and "23/23" in acc and "All reviewed" in acc
    assert n_makes > 0
