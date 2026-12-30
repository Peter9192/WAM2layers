import numpy as np
import pytest
import xarray as xr

from wam2layers.tracking.core import find_edge
from wam2layers.utils.grid import get_cell_sizes


@pytest.mark.parametrize("dlat, dlon", [(1, 1), (1, 2), (2, 1)])
def test_cell_area(dlat, dlon):
    """All grid cells together should cover the Earth, also if they are not square."""
    grid = xr.Dataset(
        coords={
            "latitude": np.arange(90, -91, -dlat),
            "longitude": np.arange(-180, 180, dlon),
        }
    )
    area, _, _ = get_cell_sizes(grid)
    earth_surface = 4 * np.pi * 6.371e6**2
    np.testing.assert_allclose(area.sum() * grid.longitude.size, earth_surface)


def test_find_edge():
    result = find_edge((3, 4), periodic=False)
    expected = np.array(
        [
            [True, True, True, True],
            [True, False, False, True],
            [True, True, True, True],
        ]
    )
    np.testing.assert_array_equal(result, expected)


def test_find_edge_periodic():
    result = find_edge((3, 4), periodic=True)
    expected = np.array(
        [
            [True, True, True, True],
            [False, False, False, False],
            [True, True, True, True],
        ]
    )
    np.testing.assert_array_equal(result, expected)
