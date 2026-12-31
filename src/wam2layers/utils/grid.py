"""The grid: the size of the cells, and which cells are neighbours.

There are two kinds. Most data has rows along a latitude and columns along a longitude, so that
the dimensions are latitude and longitude. Regional models often have a grid on a flat map, such as
a Lambert projection. Then the dimensions are y and x, and each cell has its own latitude and
longitude: these coordinates are maps. In that case, u and fx are along the rows and v and fy along
the columns of the grid, and not to the east and north. In both, the first row is in the north.
"""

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


def get_dims(grid: xr.Dataset | xr.DataArray) -> list[str]:
    """Return the names of the dimensions of a map: [rows, columns]."""
    return ["y", "x"] if is_projected(grid) else ["latitude", "longitude"]


def is_projected(grid: xr.Dataset | xr.DataArray) -> bool:
    """Return whether the grid is on a flat map, where each cell has its own latitude."""
    return grid["latitude"].ndim == 2


def get_cell_sizes(
    grid: xr.Dataset | xr.DataArray,
) -> tuple[np.ndarray, float | np.ndarray, np.ndarray]:
    """Return the area of the grid cells [m2], and the length of their sides dy and dx [m].

    Area and dx only depend on the latitude. They are columns, so that they fit arrays with
    shape [..., latitude, longitude]. For a grid on a flat map, all three are maps.
    """
    if is_projected(grid):
        dy, dx = (distance_between_neighbours(grid, axis) for axis in [0, 1])
        return dy * dx, dy, dx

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


def to_xyz(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """Return the position from the centre of the earth, in earth radii."""
    x, y = cos(latitude) * cos(longitude), cos(latitude) * sin(longitude)
    return np.stack([x, y, sin(latitude)], axis=-1)


def distance_between_neighbours(grid: xr.Dataset, axis: int) -> np.ndarray:
    """Return the size of each cell along the columns (axis 0) or rows (1) of the grid [m]."""
    position = to_xyz(grid["latitude"].values, grid["longitude"].values)
    # Half the distance between both neighbours. At the edges, continue from the cells inside
    step = np.gradient(position, axis=axis, edge_order=2)
    return EARTH_RADIUS * np.linalg.norm(step, axis=-1)


def get_corners(grid: xr.Dataset | xr.DataArray) -> np.ndarray:
    """Return the longitude and latitude of the corners of all cells: [row, column, corner, 2].

    The longitudes of a cell don't jump at the antimeridian, so they can be more than 180.
    """
    latitude, longitude = grid["latitude"].values, grid["longitude"].values
    if is_projected(grid):
        # Each corner is in the middle of four cells. Around the grid, we continue the lines
        position = np.pad(
            to_xyz(latitude, longitude),
            [(1, 1), (1, 1), (0, 0)],
            mode="reflect",
            reflect_type="odd",
        )
        position = (position[1:] + position[:-1]) / 2
        x, y, z = np.moveaxis((position[:, 1:] + position[:, :-1]) / 2, -1, 0)
        north = np.degrees(np.arctan2(z, np.hypot(x, y)))
        east = np.degrees(np.arctan2(y, x))
    else:
        step_y = (latitude[-1] - latitude[0]) / (len(latitude) - 1)
        step_x = (longitude[1] - longitude[0]) % 360  # also from 180 to -179
        unwrapped = np.unwrap(longitude, period=360)
        north = np.append(latitude - step_y / 2, latitude[-1] + step_y / 2)
        east = np.append(unwrapped - step_x / 2, unwrapped[-1] + step_x / 2)
        east, north = np.meshgrid(east, north)
    corners = np.stack([east, north], axis=-1)
    around = [corners[:-1, :-1], corners[:-1, 1:], corners[1:, 1:], corners[1:, :-1]]
    return np.stack(around, axis=2)


def turn_to_north(
    along_rows: xr.DataArray, along_columns: xr.DataArray
) -> tuple[xr.DataArray, xr.DataArray]:
    """Return the eastward and northward part of a wind or flux on a flat map."""
    latitude, longitude = (along_rows[x].values for x in ["latitude", "longitude"])
    longitude = np.unwrap(longitude, period=360)
    east = np.gradient(longitude, axis=1, edge_order=2) * cos(latitude)
    north = np.gradient(latitude, axis=1, edge_order=2)
    length = np.hypot(east, north)  # of a step along the rows
    x, y = (xr.zeros_like(along_rows) + part / length for part in [east, north])
    return along_rows * x - along_columns * y, along_rows * y + along_columns * x


def is_global(longitude: np.ndarray) -> bool:
    """Return whether the grid goes all around the world."""
    if longitude.ndim == 2:  # on a flat map
        return False
    step = (longitude[1] - longitude[0]) % 360  # also from 180 to -179
    return bool(len(longitude) * step > 360 - step / 2)


def ensure_longitude_range(ds: xr.Dataset) -> xr.Dataset:
    """Return the data with longitudes from -180 to 180, because some data has 0 to 360."""
    longitude = (ds.longitude + 180) % 360 - 180
    ds = ds.assign_coords(longitude=longitude)
    if is_projected(ds) or (np.diff(longitude) > 0).all():
        return ds  # sorting would make a copy, and that is too much for global data
    return ds.sortby("longitude")


def in_one_piece(ds: xr.Dataset) -> xr.Dataset:
    """Return the data with all neighbouring columns next to each other.

    A region can be split in two, for example by the antimeridian if longitudes run from
    -180 to 180, or by Greenwich if they run from 0 to 360. The part after the gap then
    comes first. The longitudes keep their values, for example 179, 180, -179.
    """
    if is_projected(ds):
        return ds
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
    longitude = grid["longitude"]
    longitude = longitude.where(longitude <= 180, longitude - 360)  # from 0 to 360
    after_west, before_east = west <= longitude, longitude <= east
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
    if domain is not None and is_projected(ds):
        # The smallest block with the whole box, because the rows and columns are not parallel
        inside = np.logical_and(*in_box(ds, domain)).values
        rows, columns = (np.flatnonzero(inside.any(axis=axis)) for axis in [1, 0])
        ds = ds.isel(
            y=slice(rows[0], rows[-1] + 1), x=slice(columns[0], columns[-1] + 1)
        )
    elif domain is not None:
        in_latitude, in_longitude = in_box(ds, domain)
        ds = ds.sel(latitude=in_latitude, longitude=in_longitude)
    return in_one_piece(ds)


def add_bounds(ds: xr.Dataset) -> xr.Dataset:
    """Return the data with the edges of the grid cells."""
    if is_projected(ds):
        for i, name in enumerate(["longitude", "latitude"]):
            bounds = (("y", "x", "corner"), get_corners(ds)[..., i])
            ds = ds.assign({f"{name}_bnds": bounds})
        return ds
    for name in ["latitude", "longitude"]:
        centre = ds[name].values
        half = np.median(np.diff(centre)) / 2  # not the jump at the antimeridian
        bounds = np.stack([centre - half, centre + half], axis=1)
        ds = ds.assign({f"{name}_bnds": ((name, "bnds"), bounds)})
    return ds
