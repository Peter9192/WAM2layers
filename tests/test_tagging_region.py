"""Tests for all types of tagging regions. Boxes and netCDF files are in test_io.py."""

import numpy as np
import pytest
import shapefile
import shapely
import xarray as xr

from wam2layers import load_region
from wam2layers.provenance import read_steps
from wam2layers.utils.grid import get_cell_sizes

CIRCLE = shapely.Point(6, 50).buffer(2)  # longitude, latitude and radius in degrees


def make_grid(west, east, step=0.5):
    longitude = (np.arange(west, east, step) + 180) % 360 - 180
    coords = {"latitude": np.arange(60, 40, -step), "longitude": longitude}
    return xr.Dataset(coords=coords)


def write_shapefile(file, *shapes, projection=None):
    with shapefile.Writer(file, shapeType=shapefile.POLYGON) as writer:
        writer.field("name")
        for shape in shapes:
            writer.record("shape")
            writer.shape(shapely.geometry.mapping(shape))
    if projection is not None:
        file.with_suffix(".prj").write_text(projection)
    return file


def test_shape():
    """Cells are inside, outside, or partly inside, and the area is right."""
    region = load_region(CIRCLE, make_grid(0, 12))
    assert region.sel(longitude=6, latitude=50) == 1
    assert region.sel(longitude=9, latitude=50) == 0
    assert 0 < region.sel(longitude=8, latitude=50) < 1
    np.testing.assert_allclose(region.sum() * 0.5**2, CIRCLE.area, rtol=1e-6)


def test_around_the_antimeridian():
    """Cells and shapes have longitudes from -180 to 180 or beyond, and that doesn't matter."""
    expected = load_region(CIRCLE, make_grid(0, 12)).values
    for centre in [180, -180]:
        circle = shapely.Point(centre, 50).buffer(2)
        region = load_region(circle, make_grid(174, 186))
        np.testing.assert_allclose(region, expected, atol=1e-9)
    # A shape that is cut in two at the antimeridian
    halves = [shapely.box(-180, 48, -178, 52), shapely.box(178, 48, 180, 52)]
    region = load_region(shapely.union_all(halves), make_grid(174, 186))
    np.testing.assert_allclose(region.sum() * 0.5**2, 16)


def test_all_shapes_in_a_file(tmp_path, caplog):
    """They are one region, and we say so."""
    caplog.set_level("INFO")
    box = shapely.box(1, 42, 3, 45)
    file = write_shapefile(tmp_path / "shapes.shp", CIRCLE, box, projection="GEOGCS[]")
    grid = make_grid(0, 12)
    expected = load_region(CIRCLE, grid) + load_region(box, grid)
    np.testing.assert_allclose(load_region(file, grid), expected, atol=1e-6)
    assert f"All 2 shapes in {file} together are the region" in caplog.text


def test_shapes_on_a_flat_map(tmp_path):
    """Their numbers are in meters, so we can't compare them with our grid."""
    file = write_shapefile(tmp_path / "map.shp", CIRCLE, projection='PROJCS["UTM"]')
    with pytest.raises(ValueError, match="flat map.*to_crs"):
        load_region(file, make_grid(0, 12))


def test_region_outside_the_grid(caplog):
    load_region(shapely.Point(60, 50).buffer(2), make_grid(0, 12))
    assert "is not in the grid" in caplog.text


def test_history_stays_short():
    """It has where a shape is, and not all its points."""
    region = load_region(CIRCLE, make_grid(0, 12))
    step = read_steps(region)["load_region"]
    assert step == {"region": "shape within (4.0, 48.0, 8.0, 52.0)"}


def test_region_by_name():
    """As in the documentation: a region of the IPCC."""
    regionmask = pytest.importorskip("regionmask")
    regions = regionmask.defined_regions.srex
    grid = make_grid(-180, 180)
    region = load_region(regions["CEU"].polygon, grid)
    expected = regions[["CEU"]].mask_3D(grid.longitude, grid.latitude)[0]
    area = get_cell_sizes(grid)[0]
    np.testing.assert_allclose(
        (region * area).sum(), (expected * area).sum(), rtol=0.03
    )
    assert abs(region - expected).max() < 1  # only different along the edge
