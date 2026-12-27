from itertools import pairwise

import pytest

from wam2layers.config import Config
from wam2layers.tracking.shared import get_times


def get_minutes(**changes):
    """Return the times in minutes after 18:00, for hourly input."""
    config = Config.from_yaml("tests/test_data/config_rhine.yaml")
    dates = {"tracking_start_date": "T18:00", "tracking_end_date": "T20:00"} | changes
    settings = config.model_dump() | {"input_frequency": "1h"} | dates
    for date in ["tracking_start_date", "tracking_end_date"]:
        settings[date] = "2022-08-31" + settings[date]
    config = Config(**settings)
    first = min(get_times(config)).replace(hour=18, minute=0)
    return [(t - first).total_seconds() / 60 for t in get_times(config)]


@pytest.mark.parametrize("timestep, expected", [(600, 10), (480, 7.5), (7200, 60)])
def test_equal_timesteps_in_each_interval(timestep, expected):
    times = get_minutes(timestep=timestep, tracking_direction="forward")
    assert times[0] == 0 and times[-1] == 120
    assert {t1 - t0 for t0, t1 in pairwise(times)} == {expected}


def test_start_and_end_between_input_times():
    """The parts of an interval at the start and end are divided in the same way."""
    settings = {"tracking_start_date": "T18:30", "tracking_end_date": "T19:20"}
    times = get_minutes(timestep=1200, tracking_direction="forward", **settings)
    assert times == [30, 45, 60, 80]


def test_backward_has_the_same_times_in_reverse():
    forward = get_minutes(timestep=480, tracking_direction="forward")
    assert get_minutes(timestep=480, tracking_direction="backward") == forward[::-1]
