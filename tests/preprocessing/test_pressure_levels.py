import numpy as np
import xarray as xr

from wam2layers.preprocessing.pressure_levels import extend_pressurelevels


def test_keep_decimals_of_surface_pressure():
    """ERA5 stores pressure levels as whole numbers, but surface pressure has decimals."""
    grid = {"latitude": [1.0, 0.0], "longitude": [0.0, 1.0]}
    levels = {"level": np.array([50000, 85000, 100000], dtype="int32")}
    surface = xr.DataArray(np.ones((2, 2)), grid)
    level = xr.DataArray(np.ones((3, 2, 2)), levels | grid)
    level_data = xr.Dataset({"q": level, "u": level, "v": level})
    surface_data = xr.Dataset({"qs": surface, "us": surface, "vs": surface})
    surface_data["ps"] = 101325.75 * surface
    boundary = 0.7 * surface_data["ps"] + 7000.5

    extended = extend_pressurelevels(level_data, surface_data, boundary)

    np.testing.assert_allclose(extended.p.max("level"), 101325.75, rtol=1e-12)
    assert (extended.p == boundary).any("level").all()
