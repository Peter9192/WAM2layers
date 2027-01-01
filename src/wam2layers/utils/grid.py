"""The grid: the size of the cells, and which cells are neighbours."""

from collections.abc import Sequence

import numpy as np
import xarray as xr

EARTH_RADIUS = 6.371e6  # [m]
DEGREE = 111089.56  # [m] length of 1 degree latitude

Box = tuple[float, float, float, float]  # west, south, east, north [degrees]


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


def ensure_longitude_range(ds: xr.Dataset) -> xr.Dataset:
    """Return the data with longitudes from -180 to 180, because some data has 0 to 360."""
    longitude = (ds.longitude + 180) % 360 - 180
    ds = ds.assign_coords(longitude=longitude)
    if (np.diff(longitude) > 0).all():
        return ds  # sorting would make a copy, and that is too much for global data
    return ds.sortby("longitude")


def in_one_piece(ds: xr.Dataset) -> xr.Dataset:
    """Return the data with all neighbouring columns next to each other.

    A region can be split in two, for example by the antimeridian if longitudes run from
    -180 to 180, or by Greenwich if they run from 0 to 360. The part after the gap then
    comes first. The longitudes keep their values, for example 179, 180, -179.
    """
    longitude = ds["longitude"].values
    steps = np.diff(longitude, append=longitude[0] + 360)
    start = steps.argmax() + 1  # the region begins after the widest gap
    if start == len(longitude) or steps.max() < 1.5 * steps.min():
        return ds
    return ds.roll(longitude=-start, roll_coords=True)


def in_box(grid: xr.Dataset, box: Sequence[float]) -> tuple[xr.DataArray, xr.DataArray]:
    """Return which rows and which columns are in a box.

    Arguments:
        grid: any data with a latitude and longitude
        box: west, south, east and north [degrees]. If west is larger than east, the box
            crosses the antimeridian
    """
    west, south, east, north = box
    if south >= north:
        raise ValueError(f"In the box {box}, south should be smaller than north")
    if not (-180 <= west <= 180 and -180 <= east <= 180):
        raise ValueError(f"In the box {box}, longitudes should be from -180 to 180")
    after_west, before_east = west <= grid["longitude"], grid["longitude"] <= east
    if west <= east:
        in_longitude = after_west & before_east
    else:  # across the antimeridian
        in_longitude = after_west | before_east
    return (south <= grid["latitude"]) & (grid["latitude"] <= north), in_longitude


def select_domain(ds: xr.Dataset, domain: Sequence[float] | None) -> xr.Dataset:
    """Limit the data to a box (west, south, east, north), or use all data if it is None.

    All neighbouring columns come next to each other, also if there is no domain and the
    antimeridian splits the data in two. Otherwise the tracking would remove the tag on both
    sides of the split.
    """
    if domain is not None:
        in_latitude, in_longitude = in_box(ds, domain)
        ds = ds.sel(latitude=in_latitude, longitude=in_longitude)
    return in_one_piece(ds)


def add_bounds(ds: xr.Dataset) -> xr.Dataset:
    """Return the data with the edges of the grid cells."""
    for name in ["latitude", "longitude"]:
        centre = ds[name].values
        half = np.median(np.diff(centre)) / 2  # not the jump at the antimeridian
        bounds = np.stack([centre - half, centre + half], axis=1)
        ds = ds.assign({f"{name}_bnds": ((name, "bnds"), bounds)})
    return ds
