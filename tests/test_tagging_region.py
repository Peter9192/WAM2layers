import numpy as np
import pytest
import xarray as xr

for package in ["cartopy", "geopandas", "regionmask"]:
    pytest.importorskip(package)
from wam2layers.utils.tagging_region import mask_with_regionmask

MEDITERRANEAN, NORTHERN_EUROPE = 10, 11  # numbers of the Giorgi regions


def make_mask(regions, tmp_path, west=-180, east=180):
    grid = {"latitude": np.arange(89.5, -90, -1), "longitude": np.arange(west, east)}
    xr.Dataset(coords=grid).to_netcdf(tmp_path / "grid.nc")
    region_file = tmp_path / f"region_{west}_{regions}.nc"
    mask_with_regionmask("giorgi", regions, tmp_path / "grid.nc", region_file, False)
    return xr.open_dataset(region_file).tagging_region


def test_same_region_on_smaller_grid(tmp_path):
    """Regions outside the grid should not change which region is selected."""
    on_globe = make_mask([NORTHERN_EUROPE], tmp_path)
    on_europe = make_mask([NORTHERN_EUROPE], tmp_path, west=-20, east=50)
    assert on_globe.sum() > 0
    assert on_europe.equals(on_globe.sel(longitude=on_europe.longitude))


def test_combine_regions(tmp_path):
    """The mask should be 1 in all regions."""
    both = make_mask([MEDITERRANEAN, NORTHERN_EUROPE], tmp_path)
    separate = [make_mask([i], tmp_path) for i in (MEDITERRANEAN, NORTHERN_EUROPE)]
    assert both.equals(separate[0] + separate[1])
