"""Test the option to use all levels of ERA5."""

from pathlib import Path

import cftime
import numpy as np
import pytest
import xarray as xr

from wam2layers.preprocessing.era5 import ALL_MODEL_LEVELS
from wam2layers.scripts import arco_era5
from wam2layers.scripts.era5_model_levels import FILES, read

INPUT_DIR = Path("tests/test_data/era5")
TIME = cftime.DatetimeGregorian(2022, 8, 31, 12)


def test_all_model_levels(tmp_path):
    """The layers between all 137 levels together make up the whole atmosphere."""
    for file in INPUT_DIR.glob("*.nc"):
        data = xr.open_dataset(file).sel(time=[str(TIME)])
        if "level" in data.dims:
            data = data.reindex(level=range(1, 138), method="nearest")
        data.to_netcdf(tmp_path / file.name)

    data = read(TIME, str(tmp_path / FILES), ALL_MODEL_LEVELS, "1h")

    np.testing.assert_array_equal(data.level, range(1, 138))
    np.testing.assert_allclose(data.dp.sum("level"), data.ps, rtol=1e-6)
    assert not data.q.isnull().any()


def test_missing_model_levels():
    """Don't continue with a part of the atmosphere. The test data has 22 levels."""
    with pytest.raises(KeyError, match="level"):
        read(TIME, str(INPUT_DIR / FILES), ALL_MODEL_LEVELS, "1h")


def test_all_levels_arco(monkeypatch):
    """All levels of ARCO-ERA5 are used."""
    coords = {"time": [TIME], "level": [500, 850, 1000], "latitude": [1.0, 0.0]}
    names = ["u_component_of_wind", "v_component_of_wind", "specific_humidity"]
    ones = xr.DataArray(np.ones((1, 3, 2)), coords, ["time", "level", "latitude"])
    dataset = xr.Dataset(
        {
            name: ones if name in names else 280 * ones.isel(level=0, drop=True)
            for name in arco_era5.NAMES
        }
    )
    monkeypatch.setattr(arco_era5, "open_arco", lambda: dataset)

    data = arco_era5.read(TIME, levels=None, frequency="1h")

    np.testing.assert_array_equal(data.level, [50000, 85000, 100000])
