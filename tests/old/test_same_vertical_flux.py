"""The new vertical flux is the same as the old one, before the old one is limited."""

import numpy as np
import xarray as xr

from wam2layers.old.tracking.core import calculate_fz as old_calculate_fz
from wam2layers.transport import calculate_fz
from wam2layers.utils.grid import get_cell_sizes


def test_same_vertical_flux():
    rng = np.random.default_rng(1)
    grid = {"latitude": np.arange(52.0, 46, -1), "longitude": np.arange(0.0, 7)}
    layers = xr.Dataset(coords={"layer": ["lower", "upper"], **grid})
    for name, low, high in [
        ("fx", -100, 100),
        ("fy", -100, 100),
        ("start", 10, 20),
        ("end", 10, 20),
    ]:
        layers[name] = (["layer", *grid], rng.uniform(low, high, (2, 6, 7)))
    for name in ["precip", "evap"]:
        layers[name] = (list(grid), rng.uniform(0, 1e-4, (6, 7)))
    area, dy, dx = get_cell_sizes(layers)

    # The old function needs the total through each side, and a variable for each layer
    F, S0, S1 = layers[["precip", "evap"]], xr.Dataset(), xr.Dataset()
    for i, layer in enumerate(["lower", "upper"]):
        one = layers.isel(layer=i, drop=True)
        F[f"fx_{layer}"], F[f"fy_{layer}"] = one.fx * dy, one.fy * dx
        S0[f"s_{layer}"], S1[f"s_{layer}"] = one.start, one.end
    dt = 3600
    # With this strange value for the mixing, the old function never limits the flux
    expected = old_calculate_fz(F, S0, S1, dt, kvf=-1 + 1e-9)

    names = ["fx", "fy", "precip", "evap", "start", "end"]
    fz, _ = calculate_fz(*[layers[n].values for n in names], area, dy, dx, dt)
    inside = np.s_[1:-1, 1:-1]
    assert abs(fz[inside]).min() > 0
    np.testing.assert_allclose(fz[inside], expected.values[inside], rtol=1e-6)
