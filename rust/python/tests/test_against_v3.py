"""Compare the Rust engine with version 3 of WAM2layers (Python, in `src/`), step by step.

The small reference cases never reach the limits in the model, such as the limit on the vertical
flux. So these cases are made up: random moisture and strong winds, to reach every limit.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import wam2layers_rs
import xarray as xr

import wam2layers.tracking.core as v3
from wam2layers.tracking.backtrack import backtrack
from wam2layers.tracking.forwardtrack import forwardtrack
from wam2layers.utils.grid import get_grid_info

SHAPE = (14, 23)
LATITUDE = 60 - np.arange(SHAPE[0]) * 0.5
LONGITUDE = 5 + np.arange(SHAPE[1]) * 0.5
FLUXES = ["fx_upper", "fx_lower", "fy_upper", "fy_lower", "evap", "precip"]


def dataset(**fields):
    coords = {"latitude": LATITUDE, "longitude": LONGITUDE}
    fields = {
        name: (("latitude", "longitude"), field.astype("f4").copy())
        for name, field in fields.items()
    }
    return xr.Dataset(fields, coords)


def random_input(random):
    def state():
        return dict(
            s_upper=random.uniform(1, 20, SHAPE), s_lower=random.uniform(1, 30, SHAPE)
        )

    wind = 300
    fluxes = {name: random.normal(0, wind, SHAPE) for name in FLUXES[:4]}
    fluxes |= {name: random.uniform(0, 2e-3, SHAPE) for name in FLUXES[4:]}
    return state(), state(), fluxes


class StepOfV3:
    """The same steps as in `run_experiment` of version 3, without reading files."""

    def __init__(self, direction, periodic, timestep, kvf, like_v3):
        self.config = SimpleNamespace(
            timestep=timestep, kvf=kvf, periodic_boundary=periodic
        )
        self.direction = direction
        self.like_v3 = like_v3
        zeros = np.zeros(SHAPE)
        names = ["s_track_upper_restart", "s_track_lower_restart", "losses", "gains"]
        if direction == "backward":
            names += ["e_track", "tagged_precip"]
        else:
            names += ["p_track_upper", "p_track_lower", "tagged_evap"]
        self.output = dataset(**{name: zeros for name in names})
        self.limits = {"wind": 0, "vertical": 0}

    def step(self, s0, s1, fluxes, mask):
        S0, S1, F = dataset(**s0), dataset(**s1), dataset(**fluxes)
        area, dy, dx = get_grid_info(F)
        for level in ["upper", "lower"]:
            F[f"fx_{level}"] *= dy
            F[f"fy_{level}"] *= dx
        before = F.copy(deep=True)
        no_log = SimpleNamespace(track_stability_correction=lambda *args: None)
        start = S1 if self.direction == "backward" else S0
        v3.stabilize_fluxes(F, start, no_log, self.config, None)
        # Version 3 divides rain and evaporation by the area. Undo that for the corrected model
        scale = 1 if self.like_v3 else area[:, None]
        balance = F.assign(precip=F.precip * scale, evap=F.evap * scale)
        F["f_vert"] = v3.calculate_fz(
            balance, S0, S1, self.config.timestep, self.config.kvf
        )

        self.limits["wind"] += int((abs(F.fx_upper) < 0.99 * abs(before.fx_upper)).sum())
        smallest = np.minimum(S0.s_upper + S1.s_upper, S0.s_lower + S1.s_lower) / 2
        most = smallest / (1 + self.config.kvf) / self.config.timestep
        self.limits["vertical"] += int((abs(F.f_vert) > 0.999 * most).sum())

        step = backtrack if self.direction == "backward" else forwardtrack
        step(F, S1, S0, mask, self.output, self.config)


def pair(fields, name):
    return tuple(fields[f"{name}_{level}"].astype("f4") for level in ("upper", "lower"))


@pytest.mark.parametrize("like_v3", [True, False])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_same_as_v3_when_all_limits_are_reached(
    direction, periodic, like_v3, monkeypatch
):
    if periodic:
        # Version 3 calculates the divergence as if the first and last longitude are edges.
        # Correct that here; the Rust engine has no option to repeat this mistake.
        def divergence(fx, fy):
            wide = np.concatenate([fx[:, -1:], fx, fx[:, :1]], axis=1)
            return np.gradient(wide, axis=-1)[:, 1:-1] - np.gradient(fy, axis=-2)

        monkeypatch.setattr(v3, "divergence", divergence)

    random = np.random.default_rng(1)
    options = dict(timestep=1200, kvf=2.0, periodic=periodic, like_v3=like_v3)
    python = StepOfV3(direction, **options)
    rust = wam2layers_rs.Tracker(
        LATITUDE, LONGITUDE, direction=direction, **options
    )
    mask = (random.uniform(0, 1, SHAPE) > 0.5).astype("f4")
    for _ in range(20):
        s0, s1, fluxes = random_input(random)
        python.step(s0, s1, fluxes, mask)
        rust.step(
            pair(s0, "s"),
            pair(s1, "s"),
            pair(fluxes, "fx"),
            pair(fluxes, "fy"),
            fluxes["evap"].astype("f4"),
            fluxes["precip"].astype("f4"),
            mask,
        )

    names = {
        "s_track_upper_restart": "s_track_upper",
        "s_track_lower_restart": "s_track_lower",
        "losses": "losses",
        "gains": "gains",
        "e_track": "tracked_lower",
        "tagged_precip": "tagged",
        "p_track_upper": "tracked_upper",
        "p_track_lower": "tracked_lower",
        "tagged_evap": "tagged",
    }
    results = rust.results()
    for name, expected in python.output.items():
        expected, found = expected.values, results[names[name]]
        error = abs(expected - found).max() / abs(expected).max()
        # This is rounding: with double precision in both models, the error is less than 1e-12
        assert error < 5e-5, f"{name}: {error}"

    # This test only means something if all limits are reached, also away from the edge
    assert python.limits["wind"] > 100 and python.limits["vertical"] > 100
    assert (results["losses"][2:-2, 2:-2] > 0).any()
    assert (results["gains"] > 0).any()
