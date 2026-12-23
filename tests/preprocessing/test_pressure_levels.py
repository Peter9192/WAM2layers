import numpy as np
import xarray as xr

from wam2layers.atmosphere.utils import pressure_level_edges


def test_whole_number_levels():
    """Levels stored as whole numbers give the same as decimals.

    In v3, they cut the decimals off the surface pressure.
    """
    levels = np.array([50000, 85000, 100000])
    data = xr.Dataset(
        {name: ("level", [0.001, 0.005, 0.01]) for name in ["q", "u", "v"]}
        | {"ps": 100512.7, "qs": 0.012, "us": 1.0, "vs": 2.0}
    )
    whole = pressure_level_edges(data.assign_coords(level=levels))
    decimal = pressure_level_edges(data.assign_coords(level=levels.astype(float)))
    xr.testing.assert_equal(whole, decimal)
    np.testing.assert_allclose(whole.p_bottom.max(), 100512.7, rtol=1e-12)
