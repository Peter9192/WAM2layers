"""Test the building blocks of the preprocessing."""

import numpy as np
import pytest
import xarray as xr

from wam2layers.preprocessing import (
    apply_conventions,
    close_balance,
)

GRID = {"latitude": [52.0, 51.0, 50.0], "longitude": [4.0, 5.0, 6.0, 7.0]}


@pytest.fixture
def layers():
    """Return layers without wind. Rain and evaporation differ, so water vanishes."""
    times = xr.date_range("2020-01-01", periods=3, freq="h")
    coords = {"time": times, "layer": ["lower", "upper"], **GRID}
    values = {"s": 10.0, "fx": 0.0, "fy": 0.0, "precip": 1e-4, "evap": 5e-5}
    ds = xr.Dataset(
        {name: xr.DataArray(v, coords, coords) for name, v in values.items()}
    )
    for name in ["precip", "evap"]:
        ds[name] = ds[name].isel(layer=0, drop=True)
    return ds


@pytest.fixture
def wam_input(layers):
    """Return data that follows our conventions."""
    return apply_conventions(close_balance(layers), title="Test", source="Test")


def test_vertical_flux_closes_balance(layers):
    """Rain takes the same from both layers, and only the lower one gets evaporation.

    The part that remains is divided over both layers.
    """
    result = close_balance(layers).isel(time=1, latitude=1, longitude=[1, 2])
    rain, evap = 1e-4, 5e-5
    np.testing.assert_allclose(result.residual, rain - evap)
    np.testing.assert_allclose(
        result.fz, rain / 2 - evap - (rain - evap) / 2, atol=1e-15
    )


def test_when_values_are_valid(wam_input):
    """An interval starts at the time before, and ends at its time label."""
    start, end = wam_input.time_bnds.values.T
    np.testing.assert_array_equal(end, wam_input.time)
    np.testing.assert_array_equal(end - start, np.timedelta64(1, "h"))
    assert wam_input.time.bounds == "time_bnds"
    assert wam_input.s.cell_methods == "time: point"
    assert wam_input.fx.cell_methods == "time: mean"
