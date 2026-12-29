import numpy as np
import xarray as xr

from wam2layers.preprocessing import integrate


def test_integrate_three_levels():
    """One level in the upper layer and two in the lower one, with an easy answer."""
    levels = xr.Dataset(
        {
            "u": ("level", [20, 10, 1]),
            "v": ("level", [0, -10, 1]),
            "is_lower": ("level", [False, True, True]),
        }
    )
    water = xr.DataArray([5, 10, 20], dims="level")  # kg m-2

    layers = integrate(levels, water)
    np.testing.assert_allclose(layers.s, [30, 5])  # the lower layer comes first
    np.testing.assert_allclose(layers.fx, [120, 100])
    np.testing.assert_allclose(layers.fy, [-80, 0], atol=1e-12)
