"""Test the option to use all levels of ERA5."""

from pathlib import Path

import cftime
import numpy as np
import pytest
import xarray as xr

from wam2layers.config import Config
from wam2layers.preprocessing import arco

INPUT_DIR = Path("tests/test_data/era5")
TIME = cftime.DatetimeGregorian(2022, 8, 31, 12)


@pytest.fixture
def config():
    config = Config.from_yaml("tests/test_data/config_rhine.yaml")
    config.levels = "All"
    return config


def test_all_levels_arco(config, monkeypatch):
    """All levels of ARCO-ERA5 are used."""
    coords = {"time": [TIME], "level": [500, 850, 1000], "latitude": [1.0, 0.0]}
    names = ["u_component_of_wind", "v_component_of_wind", "specific_humidity"]
    ones = xr.DataArray(np.ones((1, 3, 2)), coords, ["time", "level", "latitude"])
    dataset = xr.Dataset(
        {
            name: ones if name in names else 280 * ones.isel(level=0, drop=True)
            for name in arco.REQUIRED_VARS
        }
    )
    monkeypatch.setattr(arco, "open_arco_pl", lambda: dataset)
    config.level_type = "pressure_levels"
    config.calendar = "proleptic_gregorian"

    data, _ = arco.get_input_data(TIME, config)

    np.testing.assert_array_equal(data.level, [50000, 85000, 100000])
