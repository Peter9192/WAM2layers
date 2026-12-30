from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from wam2layers.config import BoundingBox
from wam2layers.io import (
    FILE,
    read_input,
    read_output,
    select_domain,
)
from wam2layers.tracking import get_interval

INPUT_DIR = Path("tests/test_data/verify_output/preprocessed_data")


@pytest.fixture
def ds():
    lon = np.arange(-180, 180, 30)
    lat = np.arange(90, -90, -30)
    time = np.arange(3)

    p = xr.DataArray(
        np.random.randn(len(time), len(lat), len(lon)),
        coords={"time": time, "latitude": lat, "longitude": lon},
    )
    e = xr.DataArray(
        np.random.randn(len(time), len(lat), len(lon)),
        coords={"time": time, "latitude": lat, "longitude": lon},
    )
    return xr.Dataset({"e": e, "p": p})


def test_select_domain(ds):
    """Check subdomain that fits in [-180, 180]."""
    bbox = BoundingBox(0, -20, 90, 60)
    sub = select_domain(ds, bbox)
    assert np.array_equal(sub.latitude, [60, 30, 0])
    assert np.array_equal(sub.longitude, [0, 30, 60, 90])


def test_columns_on_the_edge(ds):
    """They are in the domain, also if it crosses the antimeridian."""
    here = select_domain(ds, BoundingBox(-60, -20, 60, 60))
    across = select_domain(ds, BoundingBox(120, -20, -120, 60))
    assert np.array_equal(here.longitude, [-60, -30, 0, 30, 60])
    assert np.array_equal(across.longitude, [120, 150, -180, -150, -120])


def test_rolling_subdomain(ds):
    """Check subdomain that does not fit in [-180, 180] or [0, 360]."""
    bbox = BoundingBox(130, -20, 40, 60)
    sub = select_domain(ds, bbox)
    assert np.array_equal(sub.longitude, [150, -180, -150, -120, -90, -60, -30, 0, 30])


def test_part_of_an_interval():
    """If tracking starts in between two times in the input, both parts are the whole."""

    def read(start, end):
        start, end = f"2022-08-31T{start}", f"2022-08-31T{end}"
        return get_interval(read_input(f"{INPUT_DIR}/{FILE}", start, end), 1)

    whole = read("12:00", "13:00")
    first, second = read("12:00", "12:15"), read("12:15", "13:00")

    quarter = 0.75 * whole["start"] + 0.25 * whole["end"]
    np.testing.assert_allclose(first["end"], quarter, rtol=1e-6)
    np.testing.assert_array_equal(second["start"], first["end"])
    for name in ["eastward", "northward", "downward", "rain", "evaporation"]:
        assert abs(whole[name]).max() > 0
        np.testing.assert_allclose(first[name], whole[name] / 4, rtol=1e-6)
        np.testing.assert_allclose(first[name] + second[name], whole[name], rtol=1e-6)


def test_several_days(tmp_path):
    """The input can come from several files. All times are there once, in order."""
    today = xr.open_dataset(INPUT_DIR / "2022-08-31_fluxes_storages.nc")
    today = today.fillna(0)  # the transport at the first time is unknown
    tomorrow = today.assign_coords(time=today.time + np.timedelta64(1, "D"))
    today.to_netcdf(tmp_path / "2022-08-31_fluxes_storages.nc")
    tomorrow.to_netcdf(tmp_path / "2022-09-01_fluxes_storages.nc")

    result = read_input(f"{tmp_path}/{FILE}", "2022-08-31T22:00", "2022-09-01T01:30")
    hours = [f"{time:%d %H:%M}" for time in result.indexes["time"]]
    assert hours == ["31 22:00", "31 23:00", "01 00:00", "01 01:00", "01 01:30"]
    np.testing.assert_array_equal(result.s[1], today.s[23])
    np.testing.assert_array_equal(result.s[2], today.s[0])
    np.testing.assert_allclose(result.s[4], (today.s[1] + today.s[2]) / 2, rtol=1e-6)


def test_missing_times(tmp_path):
    """Stop if there is a gap in the input, instead of continuing with fewer times."""
    ds = xr.open_dataset(INPUT_DIR / "2022-08-31_fluxes_storages.nc")
    ds.drop_isel(time=5).to_netcdf(tmp_path / "2022-08-31_fluxes_storages.nc")
    with pytest.raises(ValueError, match="between 2022-08-31 04:00:00 and"):
        read_input(f"{tmp_path}/{FILE}", "2022-08-31T04:00", "2022-08-31T05:00")

    ds.isel(time=slice(5, None)).to_netcdf(tmp_path / "2022-08-30_fluxes_storages.nc")
    with pytest.raises(ValueError, match="starts at 2022-08-31 05:00:00"):
        read_input(f"{tmp_path}/{FILE}", "2022-08-30T00:00", "2022-08-31T12:00")


def test_read_older_output(tmp_path):
    """Files of older versions don't say what is lost, and where we limited the flux."""
    file = "tests/test_data/verify_output/backtrack_2022-08-31T18-00.nc"
    old = xr.open_dataset(file).drop_vars(["lost", "flux_factor"], errors="ignore")
    old.to_netcdf(tmp_path / "old.nc")
    result = read_output(tmp_path / "old.nc")
    np.testing.assert_array_equal(result.left_domain, old.losses[0])
    assert (result.lost == 0).all() and result.flux_factor.isnull().all()
