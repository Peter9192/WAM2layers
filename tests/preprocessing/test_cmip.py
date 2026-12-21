"""Preprocess a small, artificial CMIP dataset for which we know the answer."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from wam2layers import workflows
from wam2layers.config import Config
from wam2layers.datasets.cmip6 import LATENT_HEAT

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
    config["raw_data"] |= {
        "dataset": "cmip6",
        "location": str(tmp_path / "{variable}_*.nc"),
        "input_frequency": "6h",
    }
    config["forcing_data"] = {
        "store": str(tmp_path / "preprocessed"),
        "start_date": "2000-01-01T06:00",
        "end_date": "2000-01-01T18:00",
    }
    config["output_data"] = str(tmp_path / "output")
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(config))
    return config_file


def test_preprocess_cmip(config_file, tmp_path):
    workflows.preprocess(Config.from_yaml(config_file))
    output = xr.open_dataset(tmp_path / "preprocessed/2000-01-01_fluxes_storages.nc")

    assert list(output.time.dt.hour) == [6, 12, 18]
    assert list(output.latitude) == [12, 11, 10]  # the input is the other way around

    # The humidity decreases to 0 at the top of the atmosphere, above 5000 Pa
    total_water = HUMIDITY * (SURFACE_PRESSURE - 5000 / 2) / 9.80665
    states = output.s_upper + output.s_lower
    np.testing.assert_allclose(states, total_water, rtol=0.001)
    np.testing.assert_allclose(output.fx_lower, WIND["ua"] * output.s_lower, rtol=1e-5)
    np.testing.assert_allclose(output.fy_upper, WIND["va"] * output.s_upper, rtol=1e-5)


def test_dew_counts_as_rain(config_file, tmp_path):
    """Where evaporation is negative, water condenses. The model adds that to rain."""
    workflows.preprocess(Config.from_yaml(config_file))
    output = xr.open_dataset(tmp_path / "preprocessed/2000-01-01_fluxes_storages.nc")

    by_latitude = output.isel(time=0, longitude=0).sortby("latitude")
    np.testing.assert_allclose(by_latitude.evap, [3e-5, 0, 0])
    np.testing.assert_allclose(by_latitude.precip, [RAIN, RAIN, RAIN + 2e-5])


def test_face_fluxes(config_file, tmp_path):
    """With the same wind and humidity everywhere, the sides get the same fluxes."""
    config = yaml.safe_load(config_file.read_text())
    config["forcing_data"] |= {"face_fluxes": True, "store": str(tmp_path / "at_sides")}
    config_file.write_text(yaml.safe_dump(config))
    workflows.preprocess(Config.from_yaml(config_file))
    output = xr.open_dataset(tmp_path / "at_sides/2000-01-01_fluxes_storages.nc")

    assert "fx_lower" not in output
    np.testing.assert_allclose(
        output.fx_east_lower, WIND["ua"] * output.s_lower, rtol=1e-5
    )
    np.testing.assert_allclose(
        output.fy_south_upper, WIND["va"] * output.s_upper, rtol=1e-5
    )
