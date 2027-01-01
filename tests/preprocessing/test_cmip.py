"""Preprocess a small, artificial CMIP dataset for which we know the answer."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml
from command_line import run

from wam2layers.datasets.cmip6 import LATENT_HEAT

CONFIG_FILE = Path("tests/test_data/config_rhine_pl.yaml")

# The same everywhere, except for evaporation
HUMIDITY = 0.01  # kg/kg
WIND = {"ua": 10, "uas": 10, "va": -5, "vas": -5}  # m/s
SURFACE_PRESSURE = 100_000  # Pa
MODEL = {
    "institution_id": "MPI-M",
    "source_id": "MPI-ESM1-2-LR",
    "experiment_id": "historical",
    "variant_label": "r1i1p1f1",
    "license": "CC BY-SA 4.0",
}
RAIN = 1e-4  # kg m-2 s-1
EVAPORATION = [3e-5, 0, -2e-5]  # kg m-2 s-1, per latitude; negative is dew


@pytest.fixture
def config_file(tmp_path):
    """Write the input files, and return a config file that uses them."""
    grid = {"lat": [10.0, 11.0, 12.0], "lon": [0.0, 1.0, 2.0, 3.0]}
    levels = {"plev": [92500.0, 85000.0, 70000.0, 50000.0, 25000.0, 5000.0]}
    six_hourly = {"time": xr.date_range("2000-01-01", periods=5, freq="6h")}
    three_hourly = {"time": xr.date_range("2000-01-01T01:30", periods=8, freq="3h")}

    def write(name, value, coords, **attrs):
        shape = [len(values) for values in coords.values()]
        field = xr.DataArray(np.broadcast_to(value, shape), coords, name=name)
        field.attrs = attrs
        field.to_dataset().assign_attrs(MODEL).to_netcdf(tmp_path / f"{name}_test.nc")

    write("hus", HUMIDITY, six_hourly | levels | grid)
    write("ua", WIND["ua"], six_hourly | levels | grid)
    write("va", WIND["va"], six_hourly | levels | grid)
    write("huss", HUMIDITY, six_hourly | grid)
    write("uas", WIND["uas"], six_hourly | grid)
    write("vas", WIND["vas"], six_hourly | grid)
    write("ps", SURFACE_PRESSURE, six_hourly | grid)
    write("pr", RAIN, three_hourly | grid)
    evaporation = np.array(EVAPORATION)[:, np.newaxis]
    name = {"standard_name": "surface_upward_latent_heat_flux"}
    write("hfls", evaporation * LATENT_HEAT, three_hourly | grid, **name)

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
    run("preprocess", "cmip", config_file)
    output = xr.open_dataset(tmp_path / "preprocessed/2000-01-01_fluxes_storages.nc")

    assert list(output.time.dt.hour) == [6, 12, 18]
    assert output.source == "CMIP6, MPI-M MPI-ESM1-2-LR, historical, r1i1p1f1"
    assert output.license.startswith("CC BY-SA 4.0. Changed by WAM2layers")
    assert "standard_name" not in output.evap.attrs  # it is not latent heat anymore

    # The humidity decreases to 0 at the top of the atmosphere, above 5000 Pa
    total_water = HUMIDITY * (SURFACE_PRESSURE - 5000 / 2) / 9.80665
    np.testing.assert_allclose(output.s.sum("layer"), total_water, rtol=0.001)

    # The transport is the average of the wind at two times, that are the same here
    np.testing.assert_allclose(output.fx, WIND["ua"] * output.s, rtol=1e-5)
    np.testing.assert_allclose(output.fy, WIND["va"] * output.s, rtol=1e-5)


def test_transport_at_the_start_of_a_day(config_file, tmp_path):
    """The average needs the wind at the end of the day before, from another file."""
    for file in [*tmp_path.glob("ua_*.nc"), *tmp_path.glob("uas_*.nc")]:
        wind = xr.load_dataset(file)
        hours = xr.DataArray([0, 6, 12, 18, 24], dims="time")
        (wind * 0 + hours).to_netcdf(file)  # it increases from 0 to 24 m/s

    config = yaml.safe_load(config_file.read_text())
    config["preprocess_end_date"] = "2000-01-02T00:00"
    config_file.write_text(yaml.safe_dump(config))
    run("preprocess", "cmip", config_file)

    output = xr.open_dataset(tmp_path / "preprocessed/2000-01-02_fluxes_storages.nc")
    np.testing.assert_allclose(output.fx, (18 + 24) / 2 * output.s, rtol=1e-5)


def test_report_water_balance(config_file, tmp_path, caplog):
    """Rain falls while nothing else changes, so that water appears without a cause."""
    for file in [*tmp_path.glob("va_*.nc"), *tmp_path.glob("vas_*.nc")]:
        (xr.load_dataset(file) * 0).to_netcdf(file)  # its convergence is a cause

    caplog.set_level("INFO")
    run("preprocess", "cmip", config_file)

    rain = RAIN * 6 * 3600
    message = (
        f"{rain:.3g} appears without a cause in the input, 0 vanishes, "
        f"net +{rain:.3g}. For comparison: {rain:.3g} rain"
    )
    assert message in caplog.text


def test_latitude_is_decreasing(config_file, tmp_path):
    """The input is from south to north, but the tracking needs north to south."""
    run("preprocess", "cmip", config_file)
    output = xr.open_dataset(tmp_path / "preprocessed/2000-01-01_fluxes_storages.nc")

    np.testing.assert_array_equal(output.latitude, [12, 11, 10])
    evaporation = output.evap.isel(time=0, longitude=0)
    np.testing.assert_allclose(evaporation, [0, 0, EVAPORATION[0]], rtol=1e-6)


def test_dew_counts_as_rain(config_file, tmp_path):
    """Where evaporation is negative, water condenses. The model adds that to rain."""
    run("preprocess", "cmip", config_file)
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

    run("preprocess", "cmip", config_file)
    output = xr.open_dataset(tmp_path / "preprocessed/2000-01-01_fluxes_storages.nc")
    np.testing.assert_allclose(output.fx, WIND["ua"] * output.s, rtol=1e-5)


def move(folder, longitude):
    """Move all input data to other longitudes."""
    for file in folder.glob("*_test.nc"):
        xr.load_dataset(file).assign_coords(lon=longitude).to_netcdf(file)


@pytest.mark.parametrize(
    ("longitude", "order", "output_longitude", "output_order"),
    [
        ([178, 179, 180, 181], [0, 1, 2, 3], [-180, -179, 178, 179], [2, 3, 0, 1]),
        ([-180, -179, 178, 179], [2, 3, 0, 1], [-180, -179, 178, 179], [2, 3, 0, 1]),
        ([0, 1, 358, 359], [2, 3, 0, 1], [-2, -1, 0, 1], [0, 1, 2, 3]),
    ],
)
def test_split_region(
    config_file, tmp_path, longitude, order, output_longitude, output_order
):
    """The same weather gives the same result, also if a region is split in two.

    The order says which column, counted from the west, is where in the file."""
    file = tmp_path / "preprocessed/2000-01-01_fluxes_storages.nc"
    humidity = xr.load_dataset(tmp_path / "hus_test.nc")
    humidity["hus"] *= xr.DataArray([1.0, 1.2, 1.1, 1.4], dims="lon")
    humidity.to_netcdf(tmp_path / "hus_test.nc")
    run("preprocess", "cmip", config_file)
    expected = xr.load_dataset(file).isel(longitude=output_order)

    (tmp_path / "moved").mkdir()
    for path in tmp_path.glob("*_test.nc"):
        data = xr.load_dataset(path).isel(lon=order)
        data = data.assign_coords(lon=np.array(longitude, float))
        data.to_netcdf(tmp_path / "moved" / path.name)
    config = yaml.safe_load(config_file.read_text())
    config["filename_template"] = str(tmp_path / "moved/{variable}_*.nc")
    config["preprocessed_data_folder"] = str(tmp_path / "moved/preprocessed")
    config_file.write_text(yaml.safe_dump(config))
    run("preprocess", "cmip", config_file)
    output = xr.load_dataset(tmp_path / "moved/preprocessed" / file.name)

    np.testing.assert_array_equal(output.longitude, output_longitude)
    assert output.fz.isel(time=-1).notnull().any()
    for name in ["s", "fx", "fy", "fz"]:
        np.testing.assert_array_equal(output[name], expected[name])


def test_missing_column(config_file, tmp_path):
    """Cells next to a missing column are not neighbours, so the transport is unknown."""
    for path in tmp_path.glob("*_test.nc"):
        data = xr.load_dataset(path).assign_coords(lon=[1.0, 2.0, 5.0, 6.0])
        data.to_netcdf(path)
    with pytest.raises(ValueError, match="longitude should have equal steps"):
        run("preprocess", "cmip", config_file)


def test_missing_values(config_file, tmp_path):
    """They should not count as air without water. Below the surface they don't matter."""
    humidity = xr.load_dataset(tmp_path / "hus_test.nc")
    humidity["hus"] = humidity.hus.where(humidity.plev != 70000)
    humidity.to_netcdf(tmp_path / "hus_test.nc")
    with pytest.raises(ValueError, match="s has missing values"):
        run("preprocess", "cmip", config_file)


def test_start_of_the_data(config_file, tmp_path, caplog):
    """The transport before the first time is unknown, but the water is known."""
    config = yaml.safe_load(config_file.read_text())
    config["preprocess_start_date"] = "2000-01-01T00:00"
    config_file.write_text(yaml.safe_dump(config))
    run("preprocess", "cmip", config_file)
    output = xr.open_dataset(tmp_path / "preprocessed/2000-01-01_fluxes_storages.nc")
    assert output.s.notnull().all()
    np.testing.assert_array_equal(
        output.fx.isnull().all(["layer", "latitude", "longitude"]),
        [True, False, False, False],
    )
    assert "can't track through the intervals before 2000-01-01 00:00" in caplog.text


def test_other_input_frequency(config_file, tmp_path, caplog):
    """We use that of the data, and say so."""
    config = yaml.safe_load(config_file.read_text())
    config["input_frequency"] = "3h"
    config_file.write_text(yaml.safe_dump(config))
    run("preprocess", "cmip", config_file)
    assert "input_frequency is 3h" in caplog.text
    assert (tmp_path / "preprocessed/2000-01-01_fluxes_storages.nc").exists()


def test_other_calendar(config_file, tmp_path, caplog):
    """We use that of the data, with or without the setting."""
    settings = yaml.safe_load(config_file.read_text())
    settings.pop("calendar", None)
    for calendar in [None, "gregorian", "360_day"]:
        config = settings | ({"calendar": calendar} if calendar else {})
        config_file.write_text(yaml.safe_dump(config))
        caplog.clear()
        run("preprocess", "cmip", config_file)
        warned = "that of the data is" in caplog.text
        assert warned == (calendar == "360_day")
    output = xr.open_dataset(tmp_path / "preprocessed/2000-01-01_fluxes_storages.nc")
    assert output.time.encoding["calendar"] in ["standard", "proleptic_gregorian"]


def test_every_three_hours(config_file, tmp_path):
    """Other intervals don't work, and we say so."""
    data = xr.load_dataset(tmp_path / "ua_test.nc")
    times = xr.date_range("2000-01-01", periods=5, freq="3h")
    data.assign_coords(time=times).to_netcdf(tmp_path / "ua_test.nc")
    with pytest.raises(ValueError, match="every 6 hours"):
        run("preprocess", "cmip", config_file)


def test_parallel(config_file, tmp_path):
    """Two days at once give the same files as one after another, with all settings."""
    config = yaml.safe_load(config_file.read_text())
    config["preprocess_end_date"] = "2000-01-02T00:00"
    config["pressure_boundary_factor"] = 0.6  # not the default
    config_file.write_text(yaml.safe_dump(config))
    run("preprocess", "cmip", config_file)
    folder = tmp_path / "in_parallel"
    parallel = ["--parallel-preprocess", "--parallel-processes", 2]
    run(
        "preprocess",
        "cmip",
        config_file,
        "--preprocessed-data-folder",
        folder,
        *parallel,
    )

    files = sorted((tmp_path / "preprocessed").glob("*.nc"))
    assert len(files) == 2
    for file in files:
        expected, result = xr.load_dataset(file), xr.load_dataset(folder / file.name)
        xr.testing.assert_equal(result, expected)
