"""The grid: the size of the cells, and which cells are neighbours."""

import numpy as np
import xarray as xr

EARTH_RADIUS = 6.371e6  # [m]
DEGREE = 111089.56  # [m] length of 1 degree latitude


def sin(degrees):
    return np.sin(degrees * np.pi / 180)


def cos(degrees):
    return np.cos(degrees * np.pi / 180)


def get_cell_sizes(
    grid: xr.Dataset | xr.DataArray,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Return the area of the grid cells [m2], and the length of their sides dy and dx [m].

    Area and dx only depend on the latitude. They are columns, so that they fit arrays with
    shape [..., latitude, longitude].
    """
    latitude = grid["latitude"].values[:, None]
    longitude = grid["longitude"].values
    step_y = abs(latitude[1, 0] - latitude[0, 0])
    step_x = (longitude[1] - longitude[0]) % 360  # also from 180 to -179

    north, south = latitude + step_y / 2, latitude - step_y / 2
    dy = step_y * DEGREE
    dx = step_x * DEGREE * (cos(north) + cos(south)) / 2
    # Cells at the poles stop there
    height = sin(north.clip(max=90)) - sin(south.clip(min=-90))
    area = EARTH_RADIUS**2 * step_x * np.pi / 180 * height
    return area, dy, dx


def is_global(longitude: np.ndarray) -> bool:
    """Return whether the grid goes all around the world."""
    step = (longitude[1] - longitude[0]) % 360  # also from 180 to -179
    return bool(len(longitude) * step > 360 - step / 2)
