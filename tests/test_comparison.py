"""Tests for the comparison of runs, also on different grids."""

import numpy as np
import pytest
import shapefile
import xarray as xr
from matplotlib import pyplot as plt
from test_data.samples import lambert_grid

import wam2layers as wam
from wam2layers.io import FILE
from wam2layers.utils.grid import get_cell_sizes

INPUT_FILES = f"tests/test_data/verify_output/preprocessed_data/{FILE}"


@pytest.fixture
def catchments(tmp_path):
    """Write a shapefile with two triangles, that don't follow any grid. Return its name."""
    file = str(tmp_path / "catchments.shp")
    with shapefile.Writer(file) as shapes:
        shapes.field("name")
        for x in [3.1, 6.3]:
            shapes.record("triangle")
            shapes.poly([[(x, 48.2), (x + 1.3, 50.9), (x + 2.4, 48.7), (x, 48.2)]])
    return file


@pytest.fixture
def runs(catchments):
    """Return the output on the grid of the test data, and on one with cells twice as large."""
    fine = wam.read_input(INPUT_FILES, "2022-08-31T12:00", "2022-08-31T18:00")
    coarse = fine.coarsen(latitude=2, longitude=2, boundary="trim").mean()
    return {
        name: wam.track(wam_input, rain=wam.load_region(catchments, wam_input))
        for name, wam_input in {"fine": fine, "coarse": coarse}.items()
    }


def regular_grid(dy, dx):
    coords = {"latitude": np.arange(55, 44, -dy), "longitude": np.arange(0, 12, dx)}
    return xr.Dataset(coords=coords)


@pytest.mark.parametrize(
    "grid",
    [
        regular_grid(0.25, 0.25),
        regular_grid(0.5, 0.625),
        regular_grid(0.375, 0.375),
        lambert_grid(),
        lambert_grid(size=20000, rows=50, columns=50),
    ],
    ids=["ERA5", "MERRA-2", "JRA-3Q", "CERRA", "large cells on a map"],
)
def test_area_of_shapes(catchments, grid):
    """The region has the same area on every grid, and includes both shapes."""
    # From the corners of a triangle, on a flat map, and then for the latitude in the middle
    in_degrees = 2 * abs(1.3 * (48.7 - 48.2) - 2.4 * (50.9 - 48.2)) / 2
    middle = (48.2 + 50.9 + 48.7) / 3
    expected = in_degrees * np.cos(np.radians(middle)) * (6.371e6 * np.pi / 180) ** 2

    region = wam.load_region(catchments, grid)
    result = (region * get_cell_sizes(region)[0]).sum()
    np.testing.assert_allclose(result, expected, rtol=0.01)


def test_compare(runs):
    """The table has the mean rain in the region, and where it came from."""
    table = wam.compare(runs)
    assert list(table.index) == ["fine", "coarse"]

    output = runs["fine"]
    inside = output.tagged_region > 0
    rain = output.tagged.where(inside) / output.tagged_region  # as if all was tagged
    weights = output.tagged_region * get_cell_sizes(output)[0]
    expected = rain.weighted(weights).mean()
    np.testing.assert_allclose(table["tagged rain (mm)"]["fine"], expected, atol=0.01)

    goes_to = table.drop(columns="tagged rain (mm)")
    assert (goes_to >= 0).all(axis=None) and goes_to["found (%)"].min() > 0
    np.testing.assert_allclose(goes_to.sum(axis=1), 100, atol=0.5)  # some is lost
    # These are 0.22 mm and percentages, so this is a small difference
    np.testing.assert_allclose(table.loc["fine"], table.loc["coarse"], atol=1)
    np.testing.assert_allclose(*table["tagged rain (mm)"], rtol=0.05)


def test_maps_next_to_each_other(runs):
    """Each run has a map on its own grid, and all have the same colors."""
    fig, axes = wam.plot_comparison(runs)
    assert [ax.get_title(loc="left") for ax in axes] == ["fine", "coarse"]
    maps = [ax.collections[0] for ax in axes]
    for output, on_map in zip(runs.values(), maps, strict=True):
        np.testing.assert_allclose(on_map.get_array(), output.found.sum("layer"))
    assert maps[0].get_clim() == maps[1].get_clim()
    plt.close(fig)


def test_region_in_the_output(runs, tmp_path):
    """It is where we tagged, also after adding up parts, and in a file."""
    fine = wam.read_input(INPUT_FILES, "2022-08-31T12:00", "2022-08-31T18:00")
    parts = []
    for x in [4, 6]:
        region = wam.load_region([x, 48, x + 1, 50], fine)
        parts.append(wam.track(fine, rain=region))
        assert (parts[-1].tagged_region == region).all()
    both = wam.combine(parts)
    np.testing.assert_array_equal(
        both.tagged_region, parts[0].tagged_region + parts[1].tagged_region
    )
    wam.write_output(both, tmp_path)
    [file] = tmp_path.glob("backtrack*.nc")
    np.testing.assert_array_equal(
        wam.read_output(file).tagged_region, both.tagged_region
    )
