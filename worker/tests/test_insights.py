import numpy as np

from tracker import insights as ins
from tracker import report, review


def _rows(seed=1, sessions=6, per=60, elbow_effect=4.0):
    """Shots where makes really have a straighter elbow, the camera shifts the angles per
    session, and jump depends only on distance (closer shots go in more)."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(sessions):
        off = rng.normal(0, 8)
        for _ in range(per):
            dist = rng.uniform(1, 7)
            made = bool(rng.random() < 0.75 - 0.07 * dist)
            rows.append(dict(session_id=s, made=made, shot_distance_m=dist, form_confidence=0.9,
                             release_elbow_angle=160 + off + (elbow_effect if made else 0) + rng.normal(0, 5),
                             jump_ratio=0.1 + 0.02 * dist + rng.normal(0, 0.02),
                             launch_angle_deg=48 + rng.normal(0, 3)))
    return rows


def test_finds_a_real_difference():
    out = {i.metric: i for i in ins.analyse(_rows(), n_perm=1000)}
    e = out["release_elbow_angle"]
    assert e.verdict == "consistent" and e.p_holm < 0.01 and 2.0 < e.diff < 6.0
    assert e.sessions_agree >= 5 and "straighter" in e.summary
    assert out["launch_angle_deg"].verdict == "none"
    assert out["entry_angle_deg"].verdict == "too_few"


def test_distance_confound_is_not_a_finding():
    """Jump differs by distance only; a naive makes-vs-misses test calls it significant."""
    from scipy.stats import ttest_ind

    rows = _rows(seed=3)
    v = np.array([r["jump_ratio"] for r in rows])
    y = np.array([r["made"] for r in rows])
    assert ttest_ind(v[y], v[~y], equal_var=False).pvalue < 0.05  # naive: fooled
    jump = next(i for i in ins.analyse(rows, n_perm=1000) if i.metric == "jump_ratio")
    assert jump.verdict in ("none", "maybe")


def test_false_positive_rate_is_about_alpha():
    m = ins.BY_COLUMN["jump_ratio"]
    hits = sum(ins.analyse_metric(_rows(seed=s, sessions=3, per=40), m, n_perm=300).p_value < 0.05
               for s in range(60))
    assert hits <= 9  # ~5% of 60 = 3; generous bound


def test_low_confidence_pose_is_ignored_and_holm():
    rows = _rows()
    for r in rows:
        r["form_confidence"] = 0.2
    e = next(i for i in ins.analyse(rows, n_perm=200) if i.metric == "release_elbow_angle")
    assert e.verdict == "too_few"
    assert ins.holm([0.01, None, 0.04, 0.03]) == [0.03, None, 0.06, 0.06]


def test_format_table():
    text = ins.format_table(ins.analyse(_rows(), n_perm=200))
    assert "Elbow at release" in text and "Real difference" in text


def _shot(n, made, truth=None, zone="top 2", three=False, **kw):
    return dict(shot_number=n, made=made, truth_made=truth, zone=zone, is_three=three, video_offset_s=10.0 * n,
                release_elbow_angle=160.0, form_confidence=0.9, **kw)


def test_session_report():
    rows = [_shot(1, True), _shot(2, True), _shot(3, True, truth=False), _shot(4, False, zone="top 3", three=True),
            _shot(5, True, zone="top 3", three=True), _shot(6, False), _shot(7, False, truth=None)]
    others = {9: (False, [_shot(1, False), _shot(2, False), _shot(3, True)])}
    rep = report.build(rows, reviewed=False, others_by_session=others)
    sm = rep["summary"]
    assert (sm["makes"], sm["attempts"]) == (3, 7) and sm["twos"] == (2, 5) and sm["threes"] == (1, 2)
    assert rep["streaks"] == {"makes": 2, "misses": 2}
    assert [t.attempts for t in rep["thirds"]] == [2, 3, 2]
    top2 = next(z for z in rep["zones"] if z["zone"] == "top 2")
    assert top2["usual_attempts"] == 3 and round(top2["diff"]) == round(40 - 100 / 3)
    # reviewed: shots without a reviewed result were "not a shot"
    rows[0]["truth_made"] = True
    rep = report.build(rows, reviewed=True, others_by_session=others)
    assert rep["summary"]["attempts"] == 2


def test_vs_usual_flags_big_gaps():
    others = [[_shot(1, True)] for _ in range(4)]
    for k, s in enumerate(others):
        s[0]["release_elbow_angle"] = 160.0 + k  # usual: 161.5 ± 1.3
    rows = [_shot(1, True)]
    rows[0]["release_elbow_angle"] = 175.0
    v = next(x for x in report.vs_usual(rows, others) if x["metric"] == "release_elbow_angle")
    assert v["unusual"] and v["sessions"] == 4


def test_review_state_and_truth(tmp_path):
    rows = [_shot(n, n % 2 == 0) for n in range(1, 5)]
    st = review.load(tmp_path, "v", rows)
    assert st.source == "none" and st.progress(rows) == (0, 4)
    st.set(rows[0], "make")
    st.set(rows[1], "none")
    st.added.append({"t": 75.5, "made": False})
    review.save(tmp_path, "v", st)
    st = review.load(tmp_path, "v", rows)
    assert st.source == "review" and st.label(rows[1]) == "none" and not st.complete(rows)
    st.set(rows[2], "miss")
    st.set(rows[3], "make")
    review.write_truth(tmp_path, "v", st, rows)
    from tracker.score import parse_truth, score

    truth = parse_truth((tmp_path / "v_truth.txt").read_text())
    assert [(t.t, t.made) for t in truth] == [(10.0, True), (30.0, False), (40.0, True), (75.5, False)]
    rep = score(rows, truth)
    assert sum(p.truth is None for p in rep.pairs) == 1 and sum(p.row is None for p in rep.pairs) == 1
    assert review.parse_clock("1:15.5") == 75.5 and review.parse_clock("90") == 90.0


def test_ranges_and_svg_charts():
    from datetime import datetime, timezone

    from tracker.web import charts
    from tracker.web import queries as dashboard

    now = datetime(2026, 12, 5, tzinfo=timezone.utc)
    r = dashboard.parse_range("30d", now=now)
    assert r.since == datetime(2026, 11, 5, tzinfo=timezone.utc) and r.until is None
    assert dashboard.parse_range("all").since is None and dashboard.parse_range("nonsense").key == "90d"
    c = dashboard.parse_range("custom", "2026-12-01", "2026-12-02")
    assert c.until == datetime(2026, 12, 3, tzinfo=timezone.utc) and "from=2026-12-01" in c.query
    assert dashboard.parse_range("custom", "garbage").key == "90d"
    c = charts.line_chart(["a", "b", "c"], [{"name": "x", "values": [10, None, 30]},
                                            {"name": "y", "values": [5, 6, 7]}], unit="%", width=1000)
    assert [len(s.points) for s in c.series] == [2, 3] and c.legend and len(c.end_labels) == 2
    assert "x: 10%" in c.hovers[0].tip and "x:" not in c.hovers[1].tip
    assert charts.line_chart([], [{"name": "x", "values": []}]).empty
    narrow = charts.line_chart(["a", "b"], [{"name": "x", "values": [1, 2]}, {"name": "y", "values": [2, 1]}],
                               width=charts.NARROW)
    assert not narrow.end_labels  # phones use the legend instead of end labels
    r = charts.responsive(lambda w: charts.bar_chart(["1", "2"], [50.0, 75.0], width=w), 1000)
    assert r.wide.width == 1000 and r.narrow.width == charts.NARROW and r.wide.bars[1].value.text == "75%"
    assert charts.nice_ticks(0, 100) == [0, 25, 50, 75, 100]
