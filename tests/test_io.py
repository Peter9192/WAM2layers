import numpy as np
import pytest
import xarray as xr

from wam2layers.config import BoundingBox
from wam2layers.tracking import io
from wam2layers.tracking.io import select_subdomain

INPUT_FILE = (
    "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
)


def damage_values(ds):
    """Replace the values by zeros; in reality, they are random."""
    return ds.assign(s_upper=ds.s_upper * 0, s_lower=ds.s_lower * 0)


def damage_attributes(ds):
    """Without its units, time consists of meaningless numbers."""
    return ds.assign_coords(time=np.arange(ds.time.size))


@pytest.mark.parametrize("damage", [damage_values, damage_attributes])
def test_download_again_if_data_is_damaged(damage, monkeypatch):
    """A server can return damaged data without any error."""
    good_file = io.open_file(INPUT_FILE, bbox=None)
    downloads = iter([damage(good_file), good_file])
    monkeypatch.setattr(io, "open_file", lambda *args: next(downloads))
    monkeypatch.setattr(io.time, "sleep", lambda seconds: None)
    io.load_day.cache_clear()

    result = io.load_day("https://example.com/data.nc", bbox=None)

    assert result.equals(good_file)
    assert next(downloads, None) is None  # it did try twice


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
    sub = select_subdomain(ds, str(bbox))
    assert np.array_equal(sub.latitude, [60, 30, 0])
    assert np.array_equal(sub.longitude, [0, 30, 60, 90])


def test_rolling_subdomain(ds):
    """Check subdomain that does not fit in [-180, 180] or [0, 360]."""
    bbox = BoundingBox(130, -20, 40, 60)
    sub = select_subdomain(ds, str(bbox))
    assert np.array_equal(sub.longitude, [150, -180, -150, -120, -90, -60, -30, 0, 30])
