"""Test what is special about ERA5."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from wam2layers.datasets import arco_era5, era5
from wam2layers.datasets.era5 import MODEL_LEVELS, level_edges
from wam2layers.preprocessing import to_layers

INPUT_DIR = Path("tests/test_data/era5")
TEMPLATE = "ERA5_{year}-{month:02}-{day:02}{levtype}_{variable}.nc"
DAY = pd.Timestamp("2022-08-31")


@pytest.mark.parametrize("levels", [[20, 60, 100, 120, 130, 137], MODEL_LEVELS])
def test_levels_make_up_the_whole_atmosphere(levels):
    top, bottom = level_edges(xr.DataArray(101325.0), levels)
    thickness = bottom - top
    assert (thickness > 0).all()
    np.testing.assert_allclose(thickness.sum("level"), 101325, rtol=1e-6)


def test_exact_thickness_of_all_levels():
    """The lowest level is between 0.99763 times the surface pressure and the surface."""
    top, bottom = level_edges(xr.DataArray(1e5), MODEL_LEVELS)
    thickness = bottom - top
    np.testing.assert_allclose(thickness.sel(level=137), (1 - 0.99763) * 1e5, rtol=1e-3)


def test_integrate_levels():
    """One level in the upper layer and two in the lower one."""
    grid = {"level": [100, 120, 137]}
    on_levels = xr.Dataset(
        {
            "q": ("level", [0.001, 0.01, 0.01]),
            "u": ("level", [20, 10, 1]),
            "v": ("level", [0, -10, 1]),
            "sp": 1e5,
        },
        grid,
    )
    top, bottom = level_edges(on_levels.sp, grid["level"])
    a, b, c = on_levels.q * (bottom - top) / 9.80665

    on_levels = on_levels.assign(top=top, bottom=bottom, precip=0, evap=0)
    layers = to_layers(on_levels, boundary=111)
    np.testing.assert_allclose(layers.s, [b + c, a])  # the lower layer comes first
    np.testing.assert_allclose(layers.fx, [10 * b + c, 20 * a])
    np.testing.assert_allclose(layers.fy, [-10 * b + c, 0], atol=1e-6)

    # A tenth more water in total means a tenth more everywhere
    more = to_layers(on_levels.assign(tcw=1.1 * float(a + b + c)), boundary=111)
    xr.testing.assert_allclose(more.fx, 1.1 * layers.fx)


def test_missing_model_levels():
    """Don't continue with a part of the atmosphere. The test data has 22 levels."""
    with pytest.raises(KeyError):
        era5.load(
            str(INPUT_DIR / TEMPLATE), [DAY], "model_levels", MODEL_LEVELS, clouds=False
        )


def test_names_of_new_climate_data_store(tmp_path):
    """Since 2024, files have other names and extra coordinates."""
    folder = Path("tests/test_data/era5_pl")
    names = {"time": "valid_time", "level": "pressure_level"}
    for file in folder.glob("*.nc"):
        data = xr.load_dataset(file).assign_coords(number=0)
        data = data.rename({a: b for a, b in names.items() if a in data.dims})
        data.to_netcdf(tmp_path / file.name)

    day = pd.date_range("2020-01-01", periods=24, freq="h")
    expected = era5.load(str(folder / TEMPLATE), day, "pressure_levels", None)
    result = era5.load(str(tmp_path / TEMPLATE), day, "pressure_levels", None)
    xr.testing.assert_equal(result, expected)


def test_all_levels_arco():
    """All levels of ARCO-ERA5 are used, and the pressure is in Pa."""
    coords = {"time": [DAY], "level": [500, 850, 1000], "latitude": [1.0, 0.0]}
    ones = xr.DataArray(np.ones((1, 3, 2)), coords)
    on_levels = ["u_component_of_wind", "v_component_of_wind", "specific_humidity"]
    arco = xr.Dataset(
        {
            name: ones if name in on_levels else 280 * ones.isel(level=0, drop=True)
            for name in arco_era5.NAMES
        }
    )
    result = arco_era5.load(arco, DAY, levels=None)
    np.testing.assert_array_equal(result.level, [50000, 85000, 100000])
