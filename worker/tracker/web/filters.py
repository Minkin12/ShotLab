"""Formatting used by the templates, registered as Jinja filters ({{ value | pct }})."""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)
DASH = "–"
FT_PER_M = 3.28084


def pct(v: float | None, digits: int = 0) -> str:
    return DASH if v is None else f"{v:.{digits}f}%"


def ratio(m: int | None, a: int | None) -> float | None:
    return 100.0 * m / a if a else None


def frac(m: int | None, a: int | None) -> str:
    return f"{m}/{a}" if a else DASH


def num(v: float | None, digits: int = 1, unit: str = "") -> str:
    if v is None:
        return DASH
    sep = "" if not unit or unit in ("°", "%") else " "
    return f"{v:.{digits}f}{sep}{unit}"


def feet(meters: float | None) -> str:
    return num(meters * FT_PER_M if meters is not None else None, 0, "ft")


def clock(t: float | None) -> str:
    return DASH if t is None else f"{int(t // 60)}:{int(t % 60):02d}"


def signed(v: float | None) -> str:
    return "" if v is None else f"{v:+.0f}"


def local_tz():
    """TZ from the environment (e.g. America/New_York), else UTC."""
    name = os.environ.get("TZ", "").strip()
    if name:
        try:
            from zoneinfo import ZoneInfo

            return ZoneInfo(name)
        except Exception:  # noqa: BLE001 - unknown zone
            log.warning("unknown TZ %r - showing UTC", name)
    return timezone.utc


def _local(dt: datetime) -> datetime:
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).astimezone(local_tz())


def when(dt: datetime | None) -> str:
    return "" if dt is None else _local(dt).strftime("%a %b %-d %Y, %-I:%M %p")


def day(dt: datetime | None) -> str:
    return "" if dt is None else _local(dt).strftime("%b %-d")


def stem(video_file: str) -> str:
    return Path(video_file).stem


def pvalue(p: float | None) -> str:
    return DASH if p is None else "<0.001" if p < 0.001 else f"{p:.3f}"


FILTERS = dict(pct=pct, frac=frac, num=num, feet=feet, clock=clock, signed=signed, when=when, day=day,
               stem=stem, pvalue=pvalue)
GLOBALS = dict(ratio=ratio)
