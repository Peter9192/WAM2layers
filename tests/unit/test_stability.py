import numpy as np
import pytest

from wam2layers.model.grid import Grid, face_fluxes
from wam2layers.model.state import StepForcing
from wam2layers.model.step import courant_number, limit_fluxes


def test_no_wind():
    """Without wind, the fluxes should stay 0, and not become NaN."""
    fx, fy = np.zeros((3, 3)), np.zeros((3, 3))
    moisture = np.full((3, 3), 10)
    fx, fy, factor = limit_fluxes(fx, fy, moisture, area=1, dt=600)
    np.testing.assert_array_equal(fx, 0)
    np.testing.assert_array_equal(fy, 0)
    np.testing.assert_array_equal(factor, 1)


def test_at_most_all_moisture_leaves():
    """Only fluxes out of a cell that would lose too much are reduced.

    The middle cell holds 10, and loses 30 to the east and 20 to the north. Both are
    reduced by a factor 5. The flux into it from the west is not reduced. The arrays
    hold the flux through the east and the south side of each cell.
    """
    fx, fy = np.zeros((3, 3)), np.zeros((3, 3))
    fx[1, 0], fx[1, 1], fy[0, 1] = 4.0, 30.0, 20.0
    s = np.full((3, 3), 10.0)
    fx, fy, factor = limit_fluxes(fx, fy, s, area=1, dt=1)
    np.testing.assert_allclose(fx[1], [4, 6, 0])
    np.testing.assert_allclose(fy[0, 1], 4)
    np.testing.assert_allclose(factor[1, 1], 1 / 5)
    assert (factor[factor != factor[1, 1]] == 1).all()


@pytest.mark.parametrize("periodic", [False, True])
def test_courant_number(periodic):
    """With the same wind everywhere, the Courant number is wind * dt / dx."""
    shape = (2, 5, 6)
    s, u = np.full(shape, 10.0), 4.0  # kg/m2, m/s
    area, dx = np.full((5, 1), 2e6), np.full((5, 1), 1000)
    grid = Grid.create(area, dx, dy=2000, shape=shape[1:], periodic=periodic)
    fx, fy = face_fluxes(u * s, 0 * s, grid)
    forcing = StepForcing(s, s, fx, fy, precip=0, evap=0)

    courant = courant_number(forcing, grid, dt=100)

    # On a grid that is not periodic, nothing leaves through the east side
    inner = slice(None) if periodic else slice(None, -1)
    np.testing.assert_allclose(courant[..., inner], 4 * 100 / 1000)
