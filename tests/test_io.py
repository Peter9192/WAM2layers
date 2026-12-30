import numpy as np
import pytest
import xarray as xr

from wam2layers.config import BoundingBox
from wam2layers.tracking.io import read_output, select_subdomain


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


def test_read_older_output(tmp_path):
    """Files of older versions don't say what is lost, and where we limited the flux."""
    file = "tests/test_data/verify_output/backtrack_2022-08-31T18-00.nc"
    old = xr.open_dataset(file).drop_vars(["lost", "flux_factor"], errors="ignore")
    old.to_netcdf(tmp_path / "old.nc")
    result = read_output(tmp_path / "old.nc")
    np.testing.assert_array_equal(result.left_domain, old.losses[0])
    assert (result.lost == 0).all() and result.flux_factor.isnull().all()
