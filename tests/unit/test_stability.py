import numpy as np
import pytest

from wam2layers.tracking.core import Forcing, Grid, courant_number, stabilize_fluxes


def test_no_wind():
    """Without wind, the fluxes should stay 0, and not become NaN."""
    no_wind = np.zeros((3, 3))
    moisture = np.full((3, 3), 10)
    fx, fy, factor = stabilize_fluxes(no_wind, no_wind, moisture, area=1, dt=600)
    np.testing.assert_array_equal(fx, 0)
    np.testing.assert_array_equal(fy, 0)
    np.testing.assert_array_equal(factor, 1)


def test_at_most_all_moisture_leaves():
    """Fluxes are only reduced if needed, and keep their direction."""
    fx, fy = np.array([1.0, 30.0]), np.array([2.0, -60.0])  # kg/s
    fx, fy, factor = stabilize_fluxes(fx, fy, np.array([10, 10]), area=1, dt=1)
    np.testing.assert_allclose(fx, [1, 10 / 3])
    np.testing.assert_allclose(fy, [2, -20 / 3])
    np.testing.assert_allclose(factor, [1, 1 / 9])


@pytest.mark.parametrize("periodic", [False, True])
def test_courant_number(periodic):
    """With the same wind everywhere, the Courant number is wind * dt / dx."""
    shape = (2, 5, 6)
    s, u = np.full(shape, 10.0), 4.0  # kg/m2, m/s
    forcing = Forcing(s, s, fx=u * s, fy=0 * s, precip=0, evap=0)
    grid = Grid(
        area=np.full((5, 1), 2e6), dx=np.full((5, 1), 1000), dy=2000, periodic=periodic
    )

    courant = courant_number(forcing, grid, dt=100)

    assert courant.shape == (2, 3, 6 if periodic else 4)
    np.testing.assert_allclose(courant, 4 * 100 / 1000)
