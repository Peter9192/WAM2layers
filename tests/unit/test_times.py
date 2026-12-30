from itertools import pairwise

import numpy as np
import pytest

from wam2layers.tracking.core import reverse, split
from wam2layers.tracking.io import get_intervals
from wam2layers.utils.calendar import cftime_from_iso


def at(time):
    return cftime_from_iso(f"2022-08-31T{time}", "standard")


def make_interval():
    """Return an hour in which all water goes from 6 to 12 kg, and 3 kg of each flux moves."""
    names = ["eastward", "northward", "downward", "rain", "evaporation"]
    return {
        "time_start": at("18:00"),
        "time_end": at("19:00"),
        "water_start": np.array(6.0),
        "water_end": np.array(12.0),
        **{name: np.array(3.0) for name in names},
    }


@pytest.mark.parametrize(
    "start, end, expected",
    [
        ("18:00", "20:00", ["18:00", "19:00", "20:00"]),
        ("18:30", "20:20", ["18:30", "19:00", "20:00", "20:20"]),
        ("18:15", "18:45", ["18:15", "18:45"]),
    ],
    ids=["whole intervals", "parts at the start and end", "within one interval"],
)
def test_intervals(start, end, expected):
    expected = list(pairwise(at(time) for time in expected))
    assert get_intervals(at(start), at(end), "1h") == expected


def test_equal_timesteps():
    """Each step continues where the last one ended, and all steps together are the interval."""
    steps = list(split(make_interval(), 8))
    assert {(s["time_end"] - s["time_start"]).total_seconds() for s in steps} == {450}
    for name in ["time", "water"]:
        assert steps[0][f"{name}_start"] == make_interval()[f"{name}_start"]
        assert steps[-1][f"{name}_end"] == make_interval()[f"{name}_end"]
        for step, next_step in pairwise(steps):
            assert step[f"{name}_end"] == next_step[f"{name}_start"]
    assert sum(step["rain"] for step in steps) == 3


def test_backward_has_the_same_steps_in_reverse():
    forward = list(split(make_interval(), 8))
    backward = list(split(reverse(make_interval()), 8))
    assert [reverse(step) for step in backward[::-1]] == forward
