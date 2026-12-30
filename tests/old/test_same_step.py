"""The new timestep gives the same results as the old code, in both directions."""

from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from wam2layers.old.tracking import backtrack, core, forwardtrack
from wam2layers.tracking import find_edge, limit, reverse, track_step
from wam2layers.utils.grid import get_cell_sizes

GRID = {"latitude": np.arange(52.0, 46, -1), "longitude": np.arange(0.0, 7)}
TIMESTEP, MIXING = 3600, 3


def random_weather(wind):
    """Return the input of one timestep, with the names and units of the old code."""
    rng = np.random.default_rng(1)

    def field(low, high):
        return list(GRID), rng.uniform(low, high, (6, 7))

    F, S0, S1, tracked = (xr.Dataset(coords=GRID) for _ in range(4))
    for layer in ["lower", "upper"]:
        F[f"fx_{layer}"], F[f"fy_{layer}"] = field(-wind, wind), field(-wind, wind)
        S0[f"s_{layer}"], S1[f"s_{layer}"] = field(10, 20), field(10, 20)
        tracked[f"s_track_{layer}_restart"] = field(0, 22)  # sometimes more than fits
    F["precip"], F["evap"] = field(0, 1e-3), field(0, 1e-3)
    F["f_vert"] = field(-6e-4, 6e-4)  # below the limit, that is in calculate_fz
    return F, S0, S1, tracked, np.round(field(0, 1)[1])


def layers(ds, name):
    """Return one array with both layers. In the new code, the lower layer comes first."""
    return np.stack([ds[name.format(layer)].values for layer in ["lower", "upper"]])


@pytest.mark.parametrize("wind", [50, 1000], ids=["breeze", "storm"])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_same_step(direction, periodic, wind):
    """In the storm, both have to limit the transport."""
    F, S0, S1, tracked, region = random_weather(wind)
    backward = direction == "backward"
    area, dy, dx = get_cell_sizes(F)

    # The new code, with all water in kg per grid cell
    step = {
        "start": layers(S0, "s_{}") * area,
        "end": layers(S1, "s_{}") * area,
        "eastward": layers(F, "fx_{}") * dy * TIMESTEP,
        "northward": layers(F, "fy_{}") * dx * TIMESTEP,
        "downward": F.f_vert.values * area * TIMESTEP,
        "rain": F.precip.values * area * TIMESTEP,
        "evaporation": F.evap.values * area * TIMESTEP,
    }
    step = limit(reverse(step) if backward else step, MIXING)
    assert (step["flux_factor"].min() < 1) == (wind == 1000)
    # The last step has always removed all tracked water along the edge
    tracked = tracked.where(~find_edge((6, 7), periodic), 0)
    start = layers(tracked, "s_track_{}_restart") * area
    result, amounts = track_step(start, step, region, backward, MIXING, periodic)

    # The old code
    config = SimpleNamespace(timestep=TIMESTEP, kvf=MIXING, periodic_boundary=periodic)
    old = tracked.copy(deep=True)
    names = [
        "tagged_precip",
        "tagged_evap",
        "e_track",
        "p_track_lower",
        "p_track_upper",
    ]
    for name in [*names, "losses", "gains"]:
        old[name] = xr.zeros_like(F.precip)
    for layer in ["lower", "upper"]:
        F[f"fx_{layer}"] *= dy
        F[f"fy_{layer}"] *= dx
    log = SimpleNamespace(track_stability_correction=lambda *_: None)
    core.stabilize_fluxes(F, S1 if backward else S0, log, config, None)
    track = backtrack.backtrack if backward else forwardtrack.forwardtrack
    track(F, S1, S0, region, old, config)

    lost = amounts["left_domain"] + amounts["lost"]
    if backward:
        found, tagged = np.stack([old.e_track, 0 * old.e_track]), old.tagged_precip
    else:
        found, tagged = layers(old, "p_track_{}"), old.tagged_evap
    for new, expected in [
        (result, layers(old, "s_track_{}_restart")),
        (amounts["found"], found),
        (amounts["tagged"], tagged),
        (lost, old.losses),
        (amounts["gained"], old.gains),
    ]:
        np.testing.assert_allclose(new / area, expected, rtol=1e-9, atol=1e-9)
