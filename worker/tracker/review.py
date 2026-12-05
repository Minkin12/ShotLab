"""Shot review state: what you've marked in the review app for one session.

Kept in debug/<video>_review.json while you go. Once every detected shot has a label,
it's written out as an ordinary timed truth file (debug/<video>_truth.txt), so
`tracker eval`, `--export-crops` and everything else work exactly as before.

Labels are keyed by the shot's time in the video, not its number, so they survive
re-processing (which can renumber shots).
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .score import parse_truth, score

LABELS = ("make", "miss", "none")  # none = not a shot (false detection)
MATCH_S = 0.75  # a label belongs to the shot within this many seconds
HEADER = "# written by the ShotLab review app - edit here or in the app"
lock = threading.Lock()


@dataclass
class State:
    labels: dict[float, str] = field(default_factory=dict)  # video time -> make/miss/none
    added: list[dict] = field(default_factory=list)  # shots the tracker missed: {"t": s, "made": bool}
    source: str = "none"  # review | truth file | none
    untimed_missing: int = 0  # hand-written truth file: missed shots with no time (can't keep them)

    def label(self, row: dict) -> str | None:
        t = float(row["video_offset_s"])
        best = min(self.labels, key=lambda k: abs(k - t), default=None)
        return self.labels[best] if best is not None and abs(best - t) <= MATCH_S else None

    def set(self, row: dict, label: str) -> None:
        if label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}")
        t = float(row["video_offset_s"])
        for k in [k for k in self.labels if abs(k - t) <= MATCH_S]:
            del self.labels[k]
        self.labels[round(t, 2)] = label

    def progress(self, rows: list[dict]) -> tuple[int, int]:
        return sum(self.label(r) is not None for r in rows), len(rows)

    def complete(self, rows: list[dict]) -> bool:
        done, total = self.progress(rows)
        return done == total

    def to_json(self) -> dict:
        return {"labels": {f"{k:.2f}": v for k, v in sorted(self.labels.items())}, "added": self.added,
                "updated": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def state_path(debug: Path, stem: str) -> Path:
    return debug / f"{stem}_review.json"


def truth_path(debug: Path, stem: str) -> Path:
    return debug / f"{stem}_truth.txt"


def _from_truth(text: str, rows: list[dict]) -> State:
    """Labels from an existing (hand-written) truth file, lined up the same way eval does."""
    st = State(source="truth file")
    rep = score(rows, parse_truth(text))
    for p in rep.pairs:
        if p.row is not None:
            st.labels[round(float(p.row["video_offset_s"]), 2)] = (
                "none" if p.truth is None else "make" if p.truth.made else "miss")
        elif p.truth is not None:
            if p.truth.t is not None:
                st.added.append({"t": p.truth.t, "made": p.truth.made})
            else:
                st.untimed_missing += 1
    return st


def load(debug: Path, stem: str, rows: list[dict]) -> State:
    sp, tp = state_path(debug, stem), truth_path(debug, stem)
    if sp.exists():
        d = json.loads(sp.read_text())
        return State({float(k): v for k, v in d.get("labels", {}).items()}, d.get("added", []), "review")
    if tp.exists():
        try:
            return _from_truth(tp.read_text(), rows)
        except ValueError:
            pass  # unreadable truth file: start fresh, it's backed up before being replaced
    return State()


def save(debug: Path, stem: str, st: State) -> None:
    debug.mkdir(parents=True, exist_ok=True)
    tmp = state_path(debug, stem).with_suffix(".tmp")
    tmp.write_text(json.dumps(st.to_json(), indent=1))
    tmp.replace(state_path(debug, stem))
    st.source = "review"


def _clock(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:05.2f}"


def truth_text(st: State, rows: list[dict]) -> str:
    shots = [(float(r["video_offset_s"]), lab) for r in rows if (lab := st.label(r)) in ("make", "miss")]
    shots += [(float(a["t"]), "make" if a["made"] else "miss") for a in st.added]
    lines = [HEADER] + [f"{_clock(t)} {lab}" for t, lab in sorted(shots)]
    return "\n".join(lines) + "\n"


def write_truth(debug: Path, stem: str, st: State, rows: list[dict]) -> Path:
    """Write the truth file. A hand-written one is kept as <video>_truth.txt.bak first."""
    tp = truth_path(debug, stem)
    if tp.exists() and not tp.read_text().startswith(HEADER):
        bak = tp.with_name(tp.name + ".bak")
        if not bak.exists():
            tp.replace(bak)
    tmp = tp.with_name(tp.name + ".tmp")
    tmp.write_text(truth_text(st, rows))
    tmp.replace(tp)
    return tp


def parse_clock(text: str) -> float:
    """'1:23', '1:23.5' or '83.5' -> seconds."""
    text = text.strip()
    if ":" in text:
        m, s = text.split(":", 1)
        return int(m) * 60 + float(s)
    return float(text)
