import numpy as np

from wam2layers.tracking.core import stabilize_fluxes


def test_no_wind():
    """Without wind, the fluxes should stay 0, and not become NaN."""
    no_wind = np.zeros((3, 3))
    moisture = np.full((3, 3), 10)
    fx, fy, factor = stabilize_fluxes(no_wind, no_wind, moisture, area=1, dt=600)
    np.testing.assert_array_equal(fx, 0)
    np.testing.assert_array_equal(fy, 0)
    np.testing.assert_array_equal(factor, 1)


def test_at_most_half_of_the_moisture_leaves():
    """Fluxes are only reduced if needed, and keep their direction."""
    fx, fy = np.array([1.0, 30.0]), np.array([2.0, -60.0])  # kg/s
    fx, fy, factor = stabilize_fluxes(fx, fy, np.array([10, 10]), area=1, dt=1)
    np.testing.assert_allclose(fx, [1, 5 / 3])
    np.testing.assert_allclose(fy, [2, -10 / 3])
    np.testing.assert_allclose(factor, [1, 1 / 18])
