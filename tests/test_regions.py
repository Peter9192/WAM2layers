import numpy as np
import pytest
import regionmask
import shapely
import xarray as xr

from wam2layers.track.tagging import region_mask

MEDITERRANEAN, NORTHERN_EUROPE = 10, 11  # numbers of the Giorgi regions
GIORGI = regionmask.defined_regions.giorgi


def grid(west=-180, east=180):
    """A grid with cells of 1 degree."""
    longitude = np.arange(west, east) + 0.5
    return xr.Dataset(
        coords={"latitude": np.arange(89.5, -90, -1), "longitude": longitude}
    )


def test_same_region_on_smaller_grid():
    """A region on a regional grid is the same as on a global grid."""
    on_globe = region_mask(GIORGI[[NORTHERN_EUROPE]], grid())
    on_europe = region_mask(GIORGI[[NORTHERN_EUROPE]], grid(-20, 50))
    assert on_globe.sum() > 0
    xr.testing.assert_equal(on_europe, on_globe.sel(longitude=on_europe.longitude))


def test_combine_regions():
    """The mask is 1 in all regions."""
    both = region_mask(GIORGI[[MEDITERRANEAN, NORTHERN_EUROPE]], grid())
    separate = [
        region_mask(GIORGI[[i]], grid()) for i in (MEDITERRANEAN, NORTHERN_EUROPE)
    ]
    assert both.max() == 1
    xr.testing.assert_equal(both, separate[0] + separate[1])


@pytest.mark.parametrize("box", [(0, 10, 4, 12), (178, 10, 182, 12)], ids=str)
def test_part_of_a_cell(box):
    """Cells that are partly in the region get the part that is inside.

    The part is estimated from 10 by 10 points in each cell. The second box crosses
    the antimeridian.
    """
    west, south, east, north = box
    mask = region_mask(shapely.box(west + 0.3, south, east - 0.3, north), grid())
    assert mask.sum() == pytest.approx((east - west - 0.6) * (north - south))
    assert sorted(set(mask.values.flat)) == pytest.approx([0, 0.7, 1])


def test_shapefile():
    """The mask covers the same area as the shape: 164 000 km2."""
    mask = region_mask("tests/test_data/shape/Rhine.shp", grid(0, 15))
    km2 = 111.2**2 * np.cos(np.deg2rad(mask.latitude))
    assert (mask * km2).sum() == pytest.approx(164_000, rel=0.01)
