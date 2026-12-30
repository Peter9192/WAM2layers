import numpy as np
import pytest
import xarray as xr

from wam2layers.config import BoundingBox
from wam2layers.tracking.io import read_interval, select_subdomain
from wam2layers.utils.calendar import cftime_from_iso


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


def test_select_subdomain(ds):
    """Check subdomain that fits in [-180, 180]."""
    bbox = BoundingBox(0, -20, 90, 60)
    sub = select_subdomain(ds, bbox)
    assert np.array_equal(sub.latitude, [60, 30, 0])
    assert np.array_equal(sub.longitude, [0, 30, 60, 90])


def test_columns_on_the_edge(ds):
    """They are in the domain, also if it crosses the antimeridian."""
    here = select_subdomain(ds, BoundingBox(-60, -20, 60, 60))
    across = select_subdomain(ds, BoundingBox(120, -20, -120, 60))
    assert np.array_equal(here.longitude, [-60, -30, 0, 30, 60])
    assert np.array_equal(across.longitude, [120, 150, -180, -150, -120])


def test_rolling_subdomain(ds):
    """Check subdomain that does not fit in [-180, 180] or [0, 360]."""
    bbox = BoundingBox(130, -20, 40, 60)
    sub = select_subdomain(ds, bbox)
    assert np.array_equal(sub.longitude, [150, -180, -150, -120, -90, -60, -30, 0, 30])


def test_part_of_an_interval():
    """If tracking starts in between two times in the input, both parts are the whole."""

    def read(start, end):
        start, end = (
            cftime_from_iso(f"2022-08-31T{time}", "standard") for time in [start, end]
        )
        folder = "tests/test_data/verify_output/preprocessed_data"
        return read_interval(start, end, folder, "1h", domain=None, periodic=False)

    whole = read("12:00", "13:00")
    first, second = read("12:00", "12:15"), read("12:15", "13:00")

    quarter = 0.75 * whole["water_start"] + 0.25 * whole["water_end"]
    np.testing.assert_allclose(first["water_end"], quarter, rtol=1e-6)
    np.testing.assert_array_equal(second["water_start"], first["water_end"])
    for name in ["eastward", "northward", "downward", "rain", "evaporation"]:
        assert abs(whole[name]).max() > 0
        np.testing.assert_allclose(first[name], whole[name] / 4)
        np.testing.assert_allclose(first[name] + second[name], whole[name])
