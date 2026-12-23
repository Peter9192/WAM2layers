"""Size of the grid cells."""

import numpy as np

METERS_PER_DEGREE = 111089.56
EARTH_RADIUS = 6.371e6


def cell_sizes(lat, lon):
    """Area (m2), width (m) and height (m) of the cells; area and width per row.

    `main` takes the difference between two longitudes for the height of a cell as well.
    That goes wrong on most climate model grids, where the two are not the same.
    """
    lat, lon = np.asarray(lat, "f8"), np.asarray(lon, "f8")
    # median, because longitude can jump from 180 to -180
    dlat, dlon = abs(np.median(np.diff(lat))), np.median(np.diff(lon))
    north = np.radians(np.minimum(90.0, lat + dlat / 2))
    south = np.radians(np.maximum(-90.0, lat - dlat / 2))
    area = EARTH_RADIUS**2 * np.radians(dlon) * (np.sin(north) - np.sin(south))
    # mean of the northern and southern edge, as in main (0 at the poles)
    edges = np.radians(lat + dlat / 2), np.radians(lat - dlat / 2)
    dx = dlon * METERS_PER_DEGREE * (np.cos(edges[0]) + np.cos(edges[1])) / 2
    return area, np.maximum(dx, 0.0), float(dlat * METERS_PER_DEGREE)


def cell_sizes_of_main(lat, lon):
    """Exactly what main uses, in the precision of the coordinates, for comparisons."""
    import xarray as xr

    from wam2layers.utils.grid import get_grid_info

    grid = xr.Dataset(coords={"latitude": lat, "longitude": lon})
    area, dy, dx = get_grid_info(grid)
    return area.astype("f8"), dx[:, 0].astype("f8"), float(dy)


def is_globe(lon) -> bool:
    lon = np.asarray(lon, "f8")
    return bool(abs(len(lon) * np.median(np.diff(lon)) - 360) < 0.01)
