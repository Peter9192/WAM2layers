"""Tests of single components, with small made-up cases of which we know the answer."""

import numpy as np
import pytest
import yaml

from wam2layers.bmi.land import Land
from wam2layers.bmi.tracker import Tracker
from wam2layers.tracking.core import (
    keep_within_bounds,
    limit_horizontal_fluxes,
    vertical_exchange,
    vertical_flux,
)


def start(component, tmp_path, shape=(7, 8), **settings):
    ny, nx = shape
    config = {
        "x": (np.arange(nx) * 360 / nx - 180).tolist(),
        "y": (30.0 - 10 * np.arange(ny)).tolist(),
        "timestep": 600,
        "end_time": 6000,
        **settings,
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.dump(config))
    component.initialize(str(path))
    return component


def start_tracker(tmp_path, direction="forward", periodic=False):
    settings = {"direction": direction, "kvf": 3, "periodic_boundary": periodic}
    tracker = start(Tracker(), tmp_path, **settings)
    for when in ("start", "end"):
        tracker.values[f"s_lower_{when}"][:] = 20
        tracker.values[f"s_upper_{when}"][:] = 10
    return tracker


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_no_wind(tmp_path, direction):
    """Without wind, tagged water stays where it entered. In `main` this gives NaN."""
    tracker = start_tracker(tmp_path, direction)
    v = tracker.values
    v["evap" if direction == "forward" else "precip"][:] = 1e-4
    v["tag"][3, 3] = 1
    tracker.update()
    tracked = v["s_track_lower"] + v["s_track_upper"]
    assert tracked[3, 3] == pytest.approx(0.06)
    assert tracked.sum() == pytest.approx(0.06)


def test_direction_of_wind(tmp_path):
    for direction, column in [("forward", 4), ("backward", 2)]:
        tracker = start_tracker(tmp_path, direction)
        tracker.values["fx_lower"][:] = 200  # to the east
        tracker.values["s_track_lower"][3, 3] = 1
        tracker.update()
        rows, columns = np.nonzero(tracker.values["s_track_lower"])
        assert set(rows) == {3} and set(columns) == {3, column}


def test_periodic_boundary_has_no_edge(tmp_path):
    """It should not matter at which longitude the grid starts.

    In `main`, the vertical flux is different at the first and last longitude.
    """
    rng = np.random.default_rng(1)
    names = [k for k in Tracker.inputs if not k.startswith("s_track")]
    inputs = {key: rng.random((7, 8)) for key in names}
    for key in inputs:
        inputs[key] *= 1e-4 if key in ("precip", "evap") else 20
        inputs[key] += 10 if key.startswith("s_") else 0

    results = []
    for shift in (0, 3):
        tracker = start_tracker(tmp_path, periodic=True)
        for key, values in inputs.items():
            tracker.values[key][:] = np.roll(values, shift, axis=1)
        tracker.values["s_track_lower"][:] = 1
        for _ in range(3):
            tracker.update()
        result = {
            k: np.roll(tracker.values[k], -shift, axis=1)
            for k in Tracker.outputs
            if tracker.values[k].ndim == 2
        }
        results.append(result)
    for key in ("s_track_lower", "s_track_upper", "left_lower", "losses"):
        assert results[0][key].max() > 0
        np.testing.assert_allclose(results[0][key], results[1][key], rtol=1e-12)


def test_too_strong_wind_is_limited():
    fx, fy = np.array([[0.0, 1.0, 3.0]]), np.array([[0.0, 1.0, -1.0]])
    fx, fy, factor = limit_horizontal_fluxes(fx, fy, mass=np.full((1, 3), 4.0), dt=1)
    np.testing.assert_allclose(factor, [[1, 1, 0.5]])
    np.testing.assert_allclose(fx, [[0, 1, 1.5]])
    np.testing.assert_allclose(fy, [[0, 1, -0.5]])


@pytest.mark.parametrize("change, expected", [(1, 1), (100, 2.5), (-100, -2.5)])
def test_vertical_flux(change, expected):
    """Water that appears in the lower layer came from above, up to a limit."""
    zero, area = np.zeros((3, 3)), np.ones((3, 1))
    # The mean of both layers is 10, so the limit is 10 / (kvf + 1) = 2.5
    s0 = (np.full((3, 3), 10 - change / 2), np.full((3, 3), 10.0 + change / 2))
    s1 = (np.full((3, 3), 10 + change / 2), np.full((3, 3), 10.0 - change / 2))
    still = ((zero, zero), (zero, zero))
    fz = vertical_flux(s0, s1, still, zero, zero, area, dt=1, kvf=3)
    np.testing.assert_allclose(fz, expected)


def test_vertical_flux_with_evaporation():
    """If evaporation leaves no trace in the states, both layers share the error."""
    zero, area, same = np.zeros((3, 3)), np.ones((3, 1)), (np.full((3, 3), 10.0),) * 2
    fluxes = {"precip": zero, "evap": zero + 1}
    fz = vertical_flux(
        same, same, ((zero, zero), (zero, zero)), **fluxes, area=area, dt=1, kvf=3
    )
    np.testing.assert_allclose(fz, -0.5)


def test_vertical_exchange():
    down = vertical_exchange(np.array([2.0]), np.array([0.1]), np.array([0.5]), kvf=3)
    up = vertical_exchange(np.array([-2.0]), np.array([0.1]), np.array([0.5]), kvf=3)
    assert down == pytest.approx(2 * 0.5 + 3 * 2 * 0.4)
    assert up == pytest.approx(-2 * 0.1 + 3 * 2 * 0.4)


@pytest.mark.parametrize(
    "tracked, expected, losses, gains",
    [
        ((12, 1), (10, 3), 0, 0),  # too much in the lower layer: to the upper layer
        ((1, 7), (3, 5), 0, 0),  # and the other way around
        ((12, 5), (10, 5), 2, 0),  # doesn't fit in either: lost
        ((10, 7), (10, 5), 2, 0),
        ((-1, 2), (0, 2), 0, 1),  # negative: gained
    ],
)
def test_keep_within_bounds(tracked, expected, losses, gains):
    def field(value):
        return np.full((3, 3), float(value))

    result = keep_within_bounds(*map(field, tracked), field(10), field(5), False)
    centre = [values[1, 1] for values in result]
    np.testing.assert_allclose(centre, [*expected, losses, gains])
    # Everything on the edge is removed
    assert result[0][0, 0] == result[1][0, 0] == 0
    assert result[2][0, 0] == sum(tracked)


def test_land_conserves_water(tmp_path):
    """All tagged rain is still in the skin or soil, ran off, or evaporated again."""
    land = start(Land(), tmp_path, soil_capacity=52.0)
    v = land.values
    rng = np.random.default_rng(1)
    rained = np.zeros_like(v["precip"])
    water = v["skin"] + v["soil"]
    for _ in range(10):
        v["precip"][:] = rng.random(rained.shape) * 2e-3
        v["evap"][:] = rng.random(rained.shape) * 2e-3
        rained_before = rained.copy()
        land.update()
        # Half of the rain is tagged. The land hears about it in the next step.
        rained += v["precip"] * 600
        v["left_lower"][:] = 0.5 * rained
    tagged = v["skin_tagged"] + v["soil_tagged"] + v["runoff_tagged"] + v["recycled"]
    assert v["recycled"].min() > 0 and v["runoff_tagged"].max() > 0
    np.testing.assert_allclose(tagged, 0.5 * rained_before)
    assert (v["skin"] + v["soil"] < water + rained).all()
    assert (v["tag"] < 0.5 + 1e-9).all() and v["tag"].max() > 0.01
