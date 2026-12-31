"""Test the building blocks of the preprocessing, and the check of the result."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from wam2layers.preprocessing import (
    apply_conventions,
    check_input,
    close_balance,
    points_to_layers,
    run_in_parallel,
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
    credit = {"source": "Test", "references": "A paper", "license": "CC0"}
    return apply_conventions(close_balance(layers), "Test", credit)


def test_points_to_layers():
    """Without vertical differences, the water is humidity times thickness.

    One level is below the surface, and should not count.
    """
    pressure, boundary = 90000.75, 70000.0  # with decimals, unlike the levels
    levels = {"level": [20000, 60000, 80000, 100000], **GRID}
    data = xr.Dataset(
        {
            n: xr.DataArray(v, levels, levels)
            for n, v in [("q", 0.01), ("u", 5.0), ("v", -2.0)]
        }
    )
    surface = data.isel(level=0, drop=True).assign(p=xr.DataArray(pressure, GRID, GRID))
    data = data.where(data.level < pressure, 99)

    layers = points_to_layers(data, surface, boundary * xr.ones_like(surface.p))

    lower = 0.01 * (pressure - boundary) / 9.80665
    # From 0 at the top of the atmosphere, the humidity increases until the highest level
    upper = 0.01 * (boundary - 20000 / 2) / 9.80665
    np.testing.assert_allclose(layers.s.sel(layer="lower"), lower)
    np.testing.assert_allclose(layers.s.sel(layer="upper"), upper)
    xr.testing.assert_allclose(layers.fx, 5 * layers.s)
    xr.testing.assert_allclose(layers.fy, -2 * layers.s)
    assert not layers.chunks  # dask would keep all input in memory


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


def test_from_south_to_north(layers):
    """Some data starts in the south. The result is the same."""
    wind_to_north = 10 * np.cos(np.radians(layers.latitude))
    layers = layers.assign(fy=layers.fy + wind_to_north * layers.latitude / 50)
    result = close_balance(layers.isel(latitude=slice(None, None, -1)))
    assert abs(result.residual).max() > 1e-5  # the wind matters here
    xr.testing.assert_equal(result, close_balance(layers))


def test_when_values_are_valid(wam_input):
    """An interval starts at the time before, and ends at its time label."""
    start, end = wam_input.time_bnds.values.T
    np.testing.assert_array_equal(end, wam_input.time)
    np.testing.assert_array_equal(end - start, np.timedelta64(1, "h"))
    assert wam_input.time.bounds == "time_bnds"
    assert wam_input.s.cell_methods == "time: point"
    assert wam_input.fx.cell_methods == "time: mean"


def test_check_accepts_good_input(wam_input, caplog):
    check_input(wam_input)
    assert not caplog.text


def test_check_works_on_files(wam_input, tmp_path):
    """Also with the reference data of the workflow, that has other time units."""
    wam_input.to_netcdf(tmp_path / "test.nc")
    check_input(xr.open_dataset(tmp_path / "test.nc"))


def change_units(ds):
    return ds.assign(s=ds.s.assign_attrs(units="mm"))


@pytest.mark.parametrize(
    "mistake, message",
    [
        (lambda ds: ds.drop_vars("evap"), "evap .* should exist"),
        (lambda ds: ds.assign(precip=ds.s), "precip .* should exist"),
        (change_units, "s should have the attribute units, with 'kg m-2'"),
        (lambda ds: ds.assign(fx=ds.fx.where(ds.longitude > 4)), "fx has missing"),
        (lambda ds: ds.assign(s=ds.s.where(ds.time > ds.time[0])), "s has missing"),
        (lambda ds: ds.isel(layer=[1, 0]), "'lower' and 'upper', in that order"),
        (lambda ds: ds.isel(latitude=[2, 1, 0]), "latitude should decrease"),
        (lambda ds: ds.isel(longitude=[0, 1, 3]), "longitude should have equal steps"),
        (lambda ds: ds.assign_coords(longitude=ds.longitude + 180), "-180 and 180"),
        (lambda ds: ds.drop_vars("time_bnds"), "time_bnds should exist"),
        (lambda ds: ds.assign(time_bnds=ds.time_bnds[:, ::-1]), "each interval"),
    ],
)
def test_check_refuses_wrong_structure(wam_input, mistake, message):
    with pytest.raises(ValueError, match=message):
        check_input(mistake(wam_input))


@pytest.mark.parametrize(
    "mistake, message",
    [
        (lambda ds: ds.assign(evap=-ds.evap), "evap is between"),
        (lambda ds: ds.assign(precip=ds.precip * 3600), "precip is between"),
        (lambda ds: ds.assign(s=ds.s * 1000), "s is between"),
        (lambda ds: ds.assign_attrs(license=""), "attributes license are missing"),
    ],
)
def test_check_warns_for_unusual_values(wam_input, mistake, message, caplog):
    with xr.set_options(keep_attrs=True):
        check_input(mistake(wam_input))
    assert message in caplog.text


def test_run_as_script(tmp_path):
    """The command line has its own tests, in test_workflow.py."""
    script = Path("src/wam2layers/scripts/preprocess/era5.py")
    template = "ERA5_{year}-{month:02}-{day:02}{levtype}_{variable}.nc"
    files = f"tests/test_data/era5_pl/{template}"
    arguments = [
        "2020-01-01",
        "2020-01-01T03:00",
        "--filename-template",
        files,
        "--preprocessed-data-folder",
        tmp_path,
        "--level-type",
        "pressure_levels",
    ]
    subprocess.run([sys.executable, script, *arguments], check=True)
    result = xr.open_dataset(tmp_path / "2020-01-01_fluxes_storages.nc")
    assert list(result.time.dt.hour) == [0, 1, 2, 3]


def write_period(preprocess_start_date, preprocess_end_date, calendar, folder):
    """Stand in for the function of a script."""
    (folder / preprocess_start_date.replace(":", "")).write_text(preprocess_end_date)


def test_run_in_parallel(tmp_path):
    """Every day is done once, also around the end of February in other calendars."""
    run_in_parallel(
        write_period,
        preprocess_start_date="2020-02-28T06:00",
        preprocess_end_date="2020-03-01T18:00",
        calendar="noleap",
        folder=tmp_path,
        parallel_preprocess=True,
        parallel_processes=2,
    )
    result = {file.name: file.read_text() for file in tmp_path.iterdir()}
    assert result == {
        "2020-02-28T0600": "2020-02-28T23:59",
        "2020-03-01": "2020-03-01T18:00",
    }
