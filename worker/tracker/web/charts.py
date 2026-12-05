"""Chart geometry for the web app's SVG charts.

Python works out where everything goes; templates/_charts.html draws it. No JavaScript
chart library, so the app works without internet. Hover text is in `tip` (shown by
static/app.js).

Colours are a categorical palette validated for colour-blind separation on the app's
dark panel surface (#181b1f); series take slots in a fixed order. SVG text scales with
the drawing, so each chart is drawn at the width it's shown at: a wide version for
desktop and a narrow one for phones (see `Responsive`).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

PALETTE = ["#338ced", "#e76624", "#00a888", "#d28e05"]  # blue, orange, aqua, yellow
NARROW = 360  # phone drawing width
FULL, HALF = 1110, 530  # desktop drawing widths of full- and half-width panels


@dataclass
class Tick:
    y: float
    label: str


@dataclass
class Label:
    x: float
    y: float
    text: str


@dataclass
class Hover:
    x: float
    width: float
    tip: str


@dataclass
class Series:
    name: str
    color: str
    path: str  # SVG path through the points ("" for a single point)
    points: list[tuple[float, float]]


@dataclass
class Bar:
    path: str
    value: Label | None  # value above the bar (left out when bars are narrow)
    label: Label | None  # category below the bar (every n-th when crowded)
    note: Label | None


@dataclass
class Chart:
    kind: str  # "line" | "bar"
    width: int
    height: int
    left: float
    top: float
    plot_w: float
    plot_h: float
    y_ticks: list[Tick] = field(default_factory=list)
    x_labels: list[Label] = field(default_factory=list)
    series: list[Series] = field(default_factory=list)
    end_labels: list[Label] = field(default_factory=list)  # direct labels at the line ends
    bars: list[Bar] = field(default_factory=list)
    bar_color: str = PALETTE[0]
    hovers: list[Hover] = field(default_factory=list)
    point_r: float = 4.0
    empty: str | None = None  # message instead of a chart

    @property
    def legend(self) -> list[tuple[str, str]]:
        return [(s.name, s.color) for s in self.series] if len(self.series) >= 2 else []


@dataclass
class Responsive:
    """The same chart drawn wide (desktop) and narrow (phone); CSS shows one."""
    wide: Chart | None
    narrow: Chart


def responsive(build: Callable[[int], Chart], wide: int) -> Responsive:
    return Responsive(None if wide <= NARROW else build(wide), build(NARROW))


def nice_ticks(lo: float, hi: float, n: int = 4) -> list[float]:
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    ticks, t = [], math.floor(lo / step) * step
    while t <= hi + step * 1e-6:
        ticks.append(round(t, 10))
        t += step
    return ticks


def fmt(v: float, digits: int, unit: str) -> str:
    sep = "" if unit in ("%", "°", "") else " "
    return f"{v:.{digits}f}{sep}{unit}"


def _y_axis(lo: float, hi: float, unit: str, top: float, plot_h: float) -> tuple[list[Tick], Callable]:
    def y(v: float) -> float:
        return top + plot_h * (1 - (v - lo) / (hi - lo))

    ticks = [Tick(y(t), fmt(t, 0 if float(t).is_integer() else 1, unit)) for t in nice_ticks(lo, hi)]
    return ticks, y


def line_chart(x_labels: list[str], series: list[dict], *, unit: str = "", digits: int = 0,
               y_min: float | None = None, y_max: float | None = None, notes: list[str] | None = None,
               height: int = 230, width: int = FULL, empty: str = "No data in this range.") -> Chart:
    """series: [{"name": str, "values": [float | None per x]}], coloured in order.
    notes: an extra tooltip line per x (e.g. the number of shots)."""
    n = len(x_labels)
    values = [v for s in series for v in s["values"] if v is not None]
    if not values or n == 0:
        return Chart("line", width, height, 0, 0, 0, 0, empty=empty)
    lo = min(values) if y_min is None else y_min
    hi = max(values) if y_max is None else y_max
    if y_min is None and y_max is None:
        pad = (hi - lo) * 0.15 or 1
        lo, hi = lo - pad, hi + pad
    ticks = nice_ticks(lo, hi)
    lo, hi = min(lo, ticks[0]), max(hi, ticks[-1])

    direct = len(series) >= 2 and width > 500  # name each line at its end; phones use the legend
    left, right, top, bottom = 44, (92 if direct else 16), 12, 26
    plot_w, plot_h = width - left - right, height - top - bottom
    c = Chart("line", width, height, left, top, plot_w, plot_h, point_r=4 if n <= 40 else 2.5)
    c.y_ticks, y = _y_axis(lo, hi, unit, top, plot_h)

    def x(i: int) -> float:
        return left + (plot_w / 2 if n == 1 else plot_w * i / (n - 1))

    step = max(1, math.ceil(n / max(2, plot_w // 90)))
    c.x_labels = [Label(x(i), height - 8, x_labels[i]) for i in range(0, n, step)]

    ends = []
    for k, s in enumerate(series):
        pts = [(x(i), y(v)) for i, v in enumerate(s["values"]) if v is not None]
        path = " ".join(f"{'M' if j == 0 else 'L'}{px:.1f},{py:.1f}" for j, (px, py) in enumerate(pts))
        c.series.append(Series(s["name"], PALETTE[k % len(PALETTE)], path if len(pts) > 1 else "", pts))
        if pts:
            ends.append([pts[-1][1], s["name"]])
    if direct:  # nudge end labels apart so they don't overlap
        ends.sort()
        for k in range(1, len(ends)):
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + 13)
        c.end_labels = [Label(left + plot_w + 8, ey + 4, name) for ey, name in ends]

    col = plot_w / (n - 1) if n > 1 else plot_w
    for i in range(n):
        lines = [x_labels[i]] + [f'{s["name"]}: {fmt(s["values"][i], digits, unit)}'
                                 for s in series if s["values"][i] is not None]
        if notes and notes[i]:
            lines.append(notes[i])
        x0 = max(left, x(i) - col / 2)
        c.hovers.append(Hover(x0, max(1.0, min(left + plot_w, x(i) + col / 2) - x0), "\n".join(lines)))
    return c


def bar_chart(labels: list[str], values: list[float], *, notes: list[str] | None = None, unit: str = "%",
              digits: int = 0, y_max: float | None = 100, height: int = 220, width: int = FULL,
              empty: str = "Not enough shots in this range.") -> Chart:
    n = len(values)
    if n == 0:
        return Chart("bar", width, height, 0, 0, 0, 0, empty=empty)
    hi = y_max if y_max is not None else (max(values) * 1.15 or 1)
    hi = max(hi, nice_ticks(0, hi)[-1])
    left, right, top, bottom = 44, 10, 18, 40
    plot_w, plot_h = width - left - right, height - top - bottom
    c = Chart("bar", width, height, left, top, plot_w, plot_h)
    c.y_ticks, y = _y_axis(0, hi, unit, top, plot_h)
    slot = plot_w / n
    bw = min(56.0, slot - 2)  # >= 2 px gap between bars
    every = max(1, math.ceil(52 / slot))  # label every n-th bar when they're narrow
    base = top + plot_h
    for i, v in enumerate(values):
        cx = left + slot * (i + 0.5)
        x0, y0 = cx - bw / 2, y(v)
        r = min(4.0, base - y0, bw / 2)  # rounded data end, square on the baseline
        path = (f"M{x0:.1f},{base:.1f} L{x0:.1f},{y0 + r:.1f} Q{x0:.1f},{y0:.1f} {x0 + r:.1f},{y0:.1f} "
                f"L{x0 + bw - r:.1f},{y0:.1f} Q{x0 + bw:.1f},{y0:.1f} {x0 + bw:.1f},{y0 + r:.1f} L{x0 + bw:.1f},{base:.1f} Z")
        labelled = i % every == 0
        note = notes[i] if notes else ""
        c.bars.append(Bar(
            path,
            Label(cx, y0 - 5, fmt(v, digits, unit)) if slot >= 30 else None,
            Label(cx, height - 22, labels[i]) if labelled else None,
            Label(cx, height - 8, note) if labelled and note and every == 1 else None,
        ))
        tip = f"{labels[i]}\n{fmt(v, digits, unit)}" + (f"\n{note}" if note else "")
        c.hovers.append(Hover(left + slot * i, slot, tip))
    return c
