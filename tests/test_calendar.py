"""Calendar flags: official lecture periods, holidays, carnival and closures."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from gymstats import calendar


def test_semester_and_lecture_flags():
    first = calendar.daily_flags(date(2025, 4, 7))
    assert first["in_lecture"] == 1
    assert first["lecture_week"] == 1
    assert first["semester_break"] == 0
    assert first["days_from_lecture_start"] == 0

    last = calendar.daily_flags(date(2025, 7, 18))
    assert last["in_lecture"] == 1
    assert last["days_to_lecture_end"] == 0
    assert last["exam_phase"] == 1

    after = calendar.daily_flags(date(2025, 7, 19))
    assert after["in_lecture"] == 0
    assert after["semester_break"] == 1
    assert after["days_since_lecture_end"] == 1

    winter = calendar.daily_flags(date(2025, 10, 13))
    assert winter["in_lecture"] == 1
    assert winter["lecture_week"] == 1


def test_exam_windows_and_breaks():
    assert calendar.daily_flags(date(2026, 2, 9))["exam_window"] == 1
    assert calendar.daily_flags(date(2026, 2, 9))["exam_phase"] == 2
    assert calendar.daily_flags(date(2026, 7, 28))["exam_window"] == 1
    assert calendar.daily_flags(date(2025, 8, 1))["exam_window"] == 1
    assert calendar.daily_flags(date(2025, 8, 1))["semester_break"] == 1
    assert calendar.daily_flags(date(2025, 9, 15))["exam_window"] == 0

    assert calendar.daily_flags(date(2025, 12, 24))["christmas_break"] == 1
    assert calendar.daily_flags(date(2026, 1, 6))["christmas_break"] == 1
    assert calendar.daily_flags(date(2026, 1, 7))["christmas_break"] == 0
    assert calendar.daily_flags(date(2025, 6, 10))["pentecost_week"] == 1
    assert calendar.daily_flags(date(2026, 5, 25))["pentecost_week"] == 1
    assert calendar.daily_flags(date(2025, 6, 16))["pentecost_week"] == 0


def test_public_holidays_and_bridge_days():
    good_friday = calendar.daily_flags(date(2025, 4, 18))
    assert good_friday["public_holiday"] == 1
    assert calendar.daily_flags(date(2025, 4, 17))["day_before_holiday"] == 1
    assert calendar.daily_flags(date(2025, 4, 21))["public_holiday"] == 1
    assert calendar.daily_flags(date(2025, 4, 22))["day_after_holiday"] == 1

    may_first = calendar.daily_flags(date(2025, 5, 1))
    assert may_first["public_holiday"] == 1
    bridge = calendar.daily_flags(date(2025, 5, 2))
    assert bridge["bridge_day"] == 1
    assert bridge["day_after_holiday"] == 1

    assert calendar.daily_flags(date(2025, 6, 9))["public_holiday"] == 1  # Whit Monday
    assert calendar.daily_flags(date(2025, 10, 3))["public_holiday"] == 1
    assert calendar.daily_flags(date(2025, 11, 1))["public_holiday"] == 1


def test_carnival_from_easter():
    assert calendar.daily_flags(date(2025, 3, 3))["carnival"] == 1  # Rosenmontag
    assert calendar.daily_flags(date(2025, 3, 5))["carnival"] == 1  # Aschermittwoch
    assert calendar.daily_flags(date(2025, 3, 6))["carnival"] == 0
    assert calendar.daily_flags(date(2026, 2, 16))["carnival"] == 1


def test_closures_and_new_year():
    # The first week of August 2025 has normal readings in the archive.
    for day in range(1, 8):
        assert calendar.daily_flags(date(2025, 8, day))["gym_closed"] == 0
    assert calendar.daily_flags(date(2025, 8, 8))["gym_closed"] == 0
    assert calendar.daily_flags(date(2025, 12, 31))["gym_closed"] == 1
    assert calendar.daily_flags(date(2026, 1, 1))["gym_closed"] == 1
    assert calendar.daily_flags(date(2026, 1, 10))["new_year_week"] == 1
    assert calendar.daily_flags(date(2026, 2, 1))["new_year_week"] == 0


def test_opening_hours_in_calendar_frame():
    index = np.array(
        [
            datetime(2025, 4, 7, 8, 0),
            datetime(2025, 4, 7, 23, 30),
            datetime(2025, 4, 12, 9, 0),
            datetime(2025, 4, 12, 10, 0),
        ],
        dtype="datetime64[ns]",
    )
    frame = calendar.calendar_frame(pd.DatetimeIndex(index))
    assert frame["is_open"].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert frame["minutes_since_open"].tolist()[0] == 60.0
    assert frame["hours_to_close"].tolist()[-1] == 12.0


def test_calendar_covers_full_range_without_gaps():
    day = date(2024, 5, 14)
    last = date(2027, 12, 31)
    expected = {"in_lecture", "exam_window", "public_holiday", "carnival", "gym_closed"}
    while day <= last:
        flags = calendar.daily_flags(day)
        assert expected <= set(flags)
        assert all(np.isfinite(value) for value in flags.values())
        day += timedelta(days=1)


def test_semester_table_sorted_and_contiguous():
    assert len(calendar.SEMESTERS) >= 6
    for previous, current in zip(calendar.SEMESTERS, calendar.SEMESTERS[1:], strict=False):
        assert previous.end < current.start
    for semester in calendar.SEMESTERS:
        assert semester.start < semester.end
