import numpy as np

from wam2layers.tracking.core import stabilize_fluxes


def test_no_wind():
    """Without wind, the fluxes should stay 0, and not become NaN."""
    no_wind = np.zeros((2, 3, 3))
    fx, fy, factor = stabilize_fluxes(no_wind, no_wind, s=no_wind + 10, dt=600)

    np.testing.assert_array_equal(fx, 0)
    np.testing.assert_array_equal(fy, 0)
    np.testing.assert_array_equal(factor, 1)
