"""The size of the grid cells, and the edge of the domain."""

import numpy as np
from lonbox import wrap


def cell_sizes(grid) -> tuple[np.ndarray, float, np.ndarray]:
    """Area [m2], and length in the y and x direction [m]. Those that depend on latitude have
    the shape (latitude, 1)."""
    degree = 111089.56  # [m] length of 1 degree latitude
    radius = 6.371e6  # [m] Earth radius

    latitude = grid["latitude"].values[:, None]
    # The domain can cross the date line, so don't be fooled by a jump of 360 degrees
    dlon = abs(wrap(grid["longitude"].values[1] - grid["longitude"].values[0]))
    dlat = abs(latitude[1, 0] - latitude[0, 0])

    north = np.deg2rad(np.minimum(90.0, latitude + 0.5 * dlat))
    south = np.deg2rad(np.maximum(-90.0, latitude - 0.5 * dlat))
    area = np.deg2rad(dlon) * radius**2 * (np.sin(north) - np.sin(south))

    dy = dlat * degree
    # average of the northern and the southern side
    dx = dlon * degree * np.cos(np.deg2rad(latitude)) * np.cos(np.deg2rad(dlat / 2))
    return area, dy, dx


def edge_of_domain(area, grid, periodic: bool) -> np.ndarray:
    """True for the outermost cells. Tracked water that gets there has left the domain."""
    edge = np.ones((grid["latitude"].size, grid["longitude"].size), dtype=bool)
    edge[1:-1, slice(None) if periodic else slice(1, -1)] = False
    return edge
