from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from wam2layers.config import BoundingBox
from wam2layers.tracking.io import load_region, read_output, select_domain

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


@pytest.mark.parametrize("domain", [None, [2, 47, 8, 53]])
def test_region_in_a_file(domain):
    """A region on a larger grid than the input is fine, but not one on another grid."""
    file = "tests/test_data/region_rhine.nc"
    grid = xr.open_dataset(INPUT_DIR / "2022-08-31_fluxes_storages.nc")
    grid = select_domain(grid, domain)
    region = load_region(file, grid)
    assert region.shape == (grid.latitude.size, grid.longitude.size)
    assert region.sum() == select_domain(xr.open_dataarray(file), domain).sum() > 0

    with pytest.raises(ValueError, match="another grid"):
        load_region(file, grid.assign_coords(longitude=grid.longitude + 5))


def test_read_older_output(tmp_path):
    """Files of older versions don't say what is lost, and where we limited the flux."""
    file = "tests/test_data/verify_output/backtrack_2022-08-31T18-00.nc"
    old = xr.open_dataset(file).drop_vars(["lost", "flux_factor"], errors="ignore")
    old.to_netcdf(tmp_path / "old.nc")
    result = read_output(tmp_path / "old.nc")
    np.testing.assert_array_equal(result.left_domain, old.losses[0])
    assert (result.lost == 0).all() and result.flux_factor.isnull().all()
