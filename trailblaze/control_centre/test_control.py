"""Tests of the backend of the control centre, on the small Rhine case of the tests.

Run from the root of the repository: uv run pytest trailblaze/control_centre
"""

from pathlib import Path

import numpy as np
import pytest
import yaml
from control import Control

from wam2layers.config import Config


@pytest.fixture
def control(tmp_path):
    settings = yaml.safe_load(Path("tests/test_data/config_rhine.yaml").read_text())
    settings["preprocessed_data_folder"] = (
        "tests/test_data/verify_output/preprocessed_data"
    )
    settings["output_folder"] = str(tmp_path)
    settings["tagging_start_date"] = settings["tracking_start_date"]  # tag at once
    return Control(Config(**settings), every=4)


def assert_same(snapshot, control):
    time, state = snapshot
    assert control.sim.time == time
    for expected, field in zip(state, control.sim.state):
        np.testing.assert_array_equal(field, expected)


def test_back_gives_the_state_from_before(control):
    """Also between snapshots, and the steps after it give the same states again."""
    control.step(5)
    before = control.sim.time, control.sim.state
    control.step(6)
    again = control.sim.time, control.sim.state
    assert control.sim.state.s_track.sum() > before[1].s_track.sum() > 0

    assert control.back(6)
    assert control.steps == 5
    assert_same(before, control)
    control.step(6)
    assert_same(again, control)


def test_back_stops_at_the_oldest_snapshot(control):
    control.memory = 2.5 * sum(field.nbytes for field in control.sim.state)
    control.restart()  # keep only two snapshots
    control.step(13)  # snapshots at steps 8 and 12
    assert control.oldest == 8
    assert not control.back(10)
    assert control.steps == 8


def test_reset_gives_the_start(control):
    start = control.sim.time, control.sim.state
    control.step(3)
    control.reset()
    assert control.steps == 0
    assert_same(start, control)
    assert control.sim.state.s_track.sum() == 0


def test_restart_with_other_settings(control):
    control.step(2)
    control.restart(kvf=1, timestep=300)
    assert control.steps == 0 and control.sim.dt.total_seconds() == -300
    with pytest.raises(ValueError, match="can't be changed"):
        control.restart(tagging_region="elsewhere.nc")
