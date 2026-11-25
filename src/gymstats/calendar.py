"""RWTH Aachen academic calendar and Aachen holiday features.

The lecture periods are the official RWTH dates (see README).  Public holidays
come from the ``holidays`` package; RWTH-specific closures and carnival days
are curated because they are not statutory holidays.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
from dateutil.easter import easter

try:  # pragma: no cover - the dependency is in pyproject
    import holidays as holidays_lib
except Exception:  # pragma: no cover
    holidays_lib = None


@dataclass(frozen=True)
class Semester:
    key: str
    kind: str  # WS or SS
    start: date
    end: date
    source: str = "https://www.rwth-aachen.de/go/id/egv"


SEMESTERS: tuple[Semester, ...] = (
    Semester("SS2024", "SS", date(2024, 4, 8), date(2024, 7, 19)),
    Semester("WS2024", "WS", date(2024, 10, 7), date(2025, 1, 31)),
    Semester("SS2025", "SS", date(2025, 4, 7), date(2025, 7, 18)),
    Semester("WS2025", "WS", date(2025, 10, 13), date(2026, 2, 6)),
    Semester("SS2026", "SS", date(2026, 4, 13), date(2026, 7, 24)),
    Semester("WS2026", "WS", date(2026, 10, 12), date(2027, 2, 5)),
    Semester("SS2027", "SS", date(2027, 4, 5), date(2027, 7, 16)),
)

CHRISTMAS_BREAKS: tuple[tuple[date, date], ...] = (
    (date(2024, 12, 23), date(2025, 1, 6)),
    (date(2025, 12, 24), date(2026, 1, 6)),
    (date(2026, 12, 23), date(2027, 1, 5)),
)

PENTECOST_WEEKS: tuple[tuple[date, date], ...] = (
    (date(2024, 5, 21), date(2024, 5, 24)),
    (date(2025, 6, 10), date(2025, 6, 13)),
    (date(2026, 5, 25), date(2026, 5, 29)),
    (date(2027, 5, 18), date(2027, 5, 21)),
)

# Approximate exam windows.  RWTH does not publish a central exam calendar;
# written exams run in the weeks after the lecture period.  These windows are
# deliberately coarse and are only model features, never hard closures.
EXAM_WINDOWS: tuple[tuple[date, date], ...] = (
    (date(2024, 7, 22), date(2024, 8, 30)),
    (date(2025, 2, 3), date(2025, 3, 14)),
    (date(2025, 7, 21), date(2025, 8, 29)),
    (date(2026, 2, 9), date(2026, 3, 20)),
    (date(2026, 7, 27), date(2026, 9, 4)),
    (date(2027, 2, 8), date(2027, 3, 19)),
    (date(2027, 7, 19), date(2027, 8, 27)),
)

# Days on which the RWTH GYM was / will be closed.  Dates are from the official
# gym page and from observed zero-only days in the archive.  A closure flag is
# only a feature; the model still sees the actual observations.
GYM_CLOSURES: frozenset[date] = frozenset(
    {
        date(2024, 12, 24), date(2024, 12, 25), date(2024, 12, 26),
        date(2025, 1, 1), date(2025, 2, 27), date(2025, 3, 3),
        *[date(2025, 8, d) for d in range(1, 8)],
        date(2025, 12, 24), date(2025, 12, 25), date(2025, 12, 26), date(2025, 12, 31),
        date(2026, 1, 1), date(2026, 2, 12), date(2026, 2, 16),
        date(2026, 12, 24), date(2026, 12, 25), date(2026, 12, 26), date(2026, 12, 31),
        date(2027, 1, 1), date(2027, 2, 4), date(2027, 2, 8),
    }
)

# Official RWTH GYM hours: Mon-Fri 07:00-23:00, Sat-Sun 10:00-22:00.
OPEN_HOURS: dict[int, tuple[float, float]] = {
    0: (7.0, 23.0),
    1: (7.0, 23.0),
    2: (7.0, 23.0),
    3: (7.0, 23.0),
    4: (7.0, 23.0),
    5: (10.0, 22.0),
    6: (10.0, 22.0),
}


def _in_ranges(d: date, ranges: tuple[tuple[date, date], ...]) -> bool:
    return any(start <= d <= end for start, end in ranges)


@lru_cache(maxsize=16)
def public_holidays(years: tuple[int, ...]) -> frozenset[date]:
    if holidays_lib is None:
        return frozenset()
    try:
        cal = holidays_lib.Germany(subdiv="NW", years=list(years))
    except Exception:  # pragma: no cover - defensive
        return frozenset()
    return frozenset(cal.keys())


def holiday_dates(first: date, last: date) -> frozenset[date]:
    years = tuple(range(first.year - 1, last.year + 2))
    all_days = public_holidays(years)
    return frozenset(d for d in all_days if first - timedelta(days=2) <= d <= last + timedelta(days=2))


def semester_for(d: date) -> Semester | None:
    for semester in SEMESTERS:
        if semester.start <= d <= semester.end:
            return semester
    return None


def exam_phase(d: date) -> int:
    """0 = normal, 1 = last two lecture weeks, 2 = post-lecture exam window."""
    if _in_ranges(d, EXAM_WINDOWS):
        return 2
    semester = semester_for(d)
    if semester is not None:
        days_to_end = (semester.end - d).days
        if 0 <= days_to_end <= 13:
            return 1
    return 0


def carnival_window(d: date) -> bool:
    easter_sunday = easter(d.year)
    altweiber = easter_sunday - timedelta(days=52)
    ash_wednesday = easter_sunday - timedelta(days=46)
    return altweiber <= d <= ash_wednesday


def new_year_window(d: date) -> bool:
    return (d.month == 1 and d.day <= 21) or (d.month == 12 and d.day >= 27)


def bridge_day(d: date, holidays: frozenset[date]) -> bool:
    """A weekday off between a holiday/weekend and the weekend."""
    if d.weekday() >= 5:
        return False
    if d in holidays:
        return False
    before_holiday = (d - timedelta(days=1)) in holidays
    after_holiday = (d + timedelta(days=1)) in holidays
    friday_bridge = d.weekday() == 4 and before_holiday
    monday_bridge = d.weekday() == 0 and after_holiday
    return friday_bridge or monday_bridge


def opening_hours_for(d: date) -> tuple[float, float]:
    return OPEN_HOURS[d.weekday()]


@lru_cache(maxsize=4096)
def _daily_flags(d: date, holiday_key: frozenset[date]) -> dict[str, float]:
    semester = semester_for(d)
    in_lecture = semester is not None
    if semester is not None:
        days_from_start = (d - semester.start).days
        days_to_end = (semester.end - d).days
        lecture_week = float(max(1, days_from_start // 7 + 1))
    else:
        days_from_start = -1.0
        days_to_end = -1.0
        lecture_week = 0.0
    past_ends = [s.end for s in SEMESTERS if s.end < d]
    future_starts = [s.start for s in SEMESTERS if s.start > d]
    days_since_end = float((d - max(past_ends)).days) if past_ends and not in_lecture else -1.0
    days_to_next = float((min(future_starts) - d).days) if future_starts and not in_lecture else -1.0
    prev_holiday = (d - timedelta(days=1)) in holiday_key
    next_holiday = (d + timedelta(days=1)) in holiday_key
    return {
        "in_lecture": float(in_lecture),
        "lecture_week": lecture_week,
        "days_from_lecture_start": float(days_from_start),
        "days_to_lecture_end": float(days_to_end),
        "days_since_lecture_end": days_since_end,
        "days_to_next_lecture": days_to_next,
        "exam_phase": float(exam_phase(d)),
        "exam_window": float(_in_ranges(d, EXAM_WINDOWS)),
        "semester_break": float(not in_lecture),
        "christmas_break": float(_in_ranges(d, CHRISTMAS_BREAKS)),
        "pentecost_week": float(_in_ranges(d, PENTECOST_WEEKS)),
        "public_holiday": float(d in holiday_key),
        "day_before_holiday": float(next_holiday),
        "day_after_holiday": float(prev_holiday),
        "bridge_day": float(bridge_day(d, holiday_key)),
        "carnival": float(carnival_window(d)),
        "new_year_week": float(new_year_window(d)),
        "gym_closed": float(d in GYM_CLOSURES),
    }


def daily_flags(d: date) -> dict[str, float]:
    # The lru_cache key uses a tuple of holidays around this date only; build a
    # small local set to keep the cache effective.
    nearby = holiday_dates(d - timedelta(days=8), d + timedelta(days=8))
    return dict(_daily_flags(d, nearby))


def calendar_frame(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Vectorised calendar features for a DatetimeIndex (naive local time)."""
    if len(index) == 0:
        return pd.DataFrame(index=index)
    dates = pd.DatetimeIndex(index).normalize()
    unique_dates = pd.DatetimeIndex(sorted(set(dates)))
    rows = {d.date(): daily_flags(d.date()) for d in unique_dates}
    flags = pd.DataFrame.from_dict(rows, orient="index")
    flags.index = pd.DatetimeIndex(flags.index)
    frame = flags.reindex(dates)
    frame.index = index

    minutes = index.hour * 60 + index.minute
    open_hour = np.array([OPEN_HOURS[d.weekday()][0] for d in dates])
    close_hour = np.array([OPEN_HOURS[d.weekday()][1] for d in dates])
    open_min = open_hour * 60
    close_min = close_hour * 60
    frame["is_open"] = ((minutes >= open_min) & (minutes < close_min)).astype(float)
    frame["minutes_since_open"] = np.clip(minutes - open_min, 0, None)
    frame["minutes_to_close"] = np.clip(close_min - minutes, 0, None)
    frame["hours_since_open"] = frame["minutes_since_open"] / 60.0
    frame["hours_to_close"] = frame["minutes_to_close"] / 60.0
    return frame
