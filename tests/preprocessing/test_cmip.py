"""Preprocess a small, artificial CMIP dataset for which we know the answer."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from wam2layers.preprocessing.cmip import LATENT_HEAT
from wam2layers.preprocessing.shared import prep_experiment

CONFIG_FILE = Path("tests/test_data/config_rhine_pl.yaml")

# The same everywhere, except for evaporation
HUMIDITY = 0.01  # kg/kg
WIND = {"ua": 10, "uas": 10, "va": -5, "vas": -5}  # m/s
SURFACE_PRESSURE = 100_000  # Pa
RAIN = 1e-4  # kg m-2 s-1
EVAPORATION = [3e-5, 0, -2e-5]  # kg m-2 s-1, per latitude; negative is dew


@pytest.fixture
def config_file(tmp_path):
    """Write the input files, and return a config file that uses them."""
    grid = {"lat": [10.0, 11.0, 12.0], "lon": [0.0, 1.0, 2.0, 3.0]}
    levels = {"plev": [92500.0, 85000.0, 70000.0, 50000.0, 25000.0, 5000.0]}
    six_hourly = {"time": xr.date_range("2000-01-01", periods=5, freq="6h")}
    three_hourly = {"time": xr.date_range("2000-01-01T01:30", periods=8, freq="3h")}

    def write(name, value, coords):
        shape = [len(values) for values in coords.values()]
        field = xr.DataArray(np.broadcast_to(value, shape), coords, name=name)
        field.to_netcdf(tmp_path / f"{name}_test.nc")

    write("hus", HUMIDITY, six_hourly | levels | grid)
    write("ua", WIND["ua"], six_hourly | levels | grid)
    write("va", WIND["va"], six_hourly | levels | grid)
    write("huss", HUMIDITY, six_hourly | grid)
    write("uas", WIND["uas"], six_hourly | grid)
    write("vas", WIND["vas"], six_hourly | grid)
    write("ps", SURFACE_PRESSURE, six_hourly | grid)
    write("pr", RAIN, three_hourly | grid)
    evaporation = np.array(EVAPORATION)[:, np.newaxis]
    write("hfls", evaporation * LATENT_HEAT, three_hourly | grid)

    config = yaml.safe_load(CONFIG_FILE.read_text())
    config["filename_template"] = str(tmp_path / "{variable}_*.nc")
    config["preprocessed_data_folder"] = str(tmp_path / "preprocessed")
    config["output_folder"] = str(tmp_path / "output")
    config["preprocess_start_date"] = "2000-01-01T06:00"
    config["preprocess_end_date"] = "2000-01-01T18:00"
    config["input_frequency"] = "6h"
    config["levels"] = "All"
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(config))
    return config_file


def test_preprocess_cmip(config_file, tmp_path):
    prep_experiment(config_file, data_source="CMIP")
    output = xr.open_dataset(tmp_path / "preprocessed/2000-01-01_fluxes_storages.nc")

    assert list(output.time.dt.hour) == [6, 12, 18]

    # The humidity decreases to 0 at the top of the atmosphere, above 5000 Pa
    total_water = HUMIDITY * (SURFACE_PRESSURE - 5000 / 2) / 9.80665
    states = output.s_upper + output.s_lower
    np.testing.assert_allclose(states, total_water, rtol=0.001)
    np.testing.assert_allclose(output.fx_lower, WIND["ua"] * output.s_lower, rtol=1e-5)
    np.testing.assert_allclose(output.fy_upper, WIND["va"] * output.s_upper, rtol=1e-5)


def test_latitude_is_decreasing(config_file, tmp_path):
    """The input is from south to north, but the tracking needs north to south."""
    prep_experiment(config_file, data_source="CMIP")
    output = xr.open_dataset(tmp_path / "preprocessed/2000-01-01_fluxes_storages.nc")

    np.testing.assert_array_equal(output.latitude, [12, 11, 10])
    evaporation = output.evap.isel(time=0, longitude=0)
    np.testing.assert_allclose(evaporation, [0, 0, EVAPORATION[0]], rtol=1e-6)


def test_dew_counts_as_rain(config_file, tmp_path):
    """Where evaporation is negative, water condenses. The model adds that to rain."""
    prep_experiment(config_file, data_source="CMIP")
    output = xr.open_dataset(tmp_path / "preprocessed/2000-01-01_fluxes_storages.nc")

    by_latitude = output.isel(time=0, longitude=0).sortby("latitude")
    np.testing.assert_allclose(by_latitude.evap, [3e-5, 0, 0])
    np.testing.assert_allclose(by_latitude.precip, [RAIN, RAIN, RAIN + 2e-5])


def test_select_levels(config_file, tmp_path):
    """Only use the levels in the config. Here the wind is wrong at the other level."""
    for file in tmp_path.glob("ua_*.nc"):
        ua = xr.load_dataset(file)
        ua["ua"] = ua.ua.where(ua.plev != 50000, 100)
        ua.to_netcdf(file)

    config = yaml.safe_load(config_file.read_text())
    config["levels"] = [92500, 85000, 70000, 25000, 5000]
    config_file.write_text(yaml.safe_dump(config))

    prep_experiment(config_file, data_source="CMIP")
    output = xr.open_dataset(tmp_path / "preprocessed/2000-01-01_fluxes_storages.nc")
    np.testing.assert_allclose(output.fx_upper, WIND["ua"] * output.s_upper, rtol=1e-5)
