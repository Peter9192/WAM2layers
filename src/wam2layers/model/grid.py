"""The grid: the size of its cells, which sides are open, and the fluxes through them."""

from typing import NamedTuple

import numpy as np


class Grid(NamedTuple):
    """The size of the grid cells, and which sides are open. Use Grid.create."""

    area: np.ndarray  # m2, [M, 1]
    dx: np.ndarray  # length of the north and south sides, m, [M, 1]
    dy: float  # length of the east and west sides, m
    open_east: np.ndarray  # 1 if moisture can pass the east side of a cell, [M, N]
    open_south: np.ndarray  # 1 if moisture can pass the south side of a cell, [M, N]
    boundary: np.ndarray  # True for the cells at the edge of the domain, [M, N]

    @classmethod
    def create(cls, area, dx, dy, shape, periodic=False):
        """The east side of the last column is only open if the grid is periodic."""
        open_east, open_south = np.ones(shape), np.ones(shape)
        open_south[-1] = 0
        if not periodic:
            open_east[:, -1] = 0
        boundary = get_boundary(np.zeros(shape), periodic)
        return cls(area, dx, dy, open_east, open_south, boundary)

    @classmethod
    def of(cls, ds, periodic=False):
        """The grid of a dataset with latitude and longitude, such as forcing data."""
        area, dy, dx = get_grid_info(ds)
        shape = (ds.sizes["latitude"], ds.sizes["longitude"])
        return cls.create(area[:, np.newaxis], dx, dy, shape, periodic)


def face_fluxes(fx, fy, grid: Grid, at_sides=False):
    """Return the fluxes through the east and the south side of each grid cell, in kg/s.

    The flux through a side is the average of the two cells next to it. Nothing flows
    through the outer sides of the grid, except east-west if the grid is periodic.

    At the edge: each array has one face per cell, also where there is no neighbour.
    The east side of the last column and the south side of the last row are outer
    faces, and are set to 0. The west side of the first column and the north side of
    the first row are those same zeros, rolled around (see west_and_north). So of the
    M x N values, M x (N-1) east-west and (M-1) x N north-south faces are interior, as
    on any finite grid; on a periodic grid all M x N east-west faces are. Moisture
    still leaves the domain: what reaches the cells at the edge is removed and counted
    as losses (see move).

    Why the average: the preprocessed data only has the flux in each cell, integrated
    over a layer. Where a cell holds much less moisture than its neighbour, the average
    can take more out of it in one step than it holds. With two layers that hardly
    happens (Courant number at most 1.2 for Eiffel), but with ten layers, thin dry
    layers reached 770. Using the moisture of the upwind cell instead only helps in one
    direction of time: tracking backward, the other cell loses the moisture (863). See
    trailblaze/FINDINGS.md, third round.

    Preprocessing can also give the fluxes through the sides already (at_sides; see
    the setting face_fluxes). Then they only need to be multiplied by the length of
    the sides.

    Arguments:
        fx: eastward flux at the centre of the grid cells in kg/m/s, [..., M, N]
        fy: northward flux at the centre of the grid cells in kg/m/s, [..., M, N]
        grid: the size of the grid cells, and which sides are open
        at_sides: whether fx and fy are already at the east and the south side

    Returns:
        fx: eastward flux through the east side of each cell, [..., M, N]
        fy: northward flux through the south side of each cell, [..., M, N]
    """
    if at_sides:  # the south side is as long as the average of the two cells
        east, south = fx * grid.dy, fy * (grid.dx + np.roll(grid.dx, -1, axis=-2)) / 2
    else:
        fx, fy = fx * grid.dy, fy * grid.dx
        east = (fx + np.roll(fx, -1, axis=-1)) / 2
        south = (fy + np.roll(fy, -1, axis=-2)) / 2
    return east * grid.open_east, south * grid.open_south


def west_and_north(fx, fy):
    """Return the fluxes through the west and the north side of each grid cell."""
    return np.roll(fx, 1, axis=-1), np.roll(fy, 1, axis=-2)


def net_outflow(fx, fy):
    """Return the net outflow of each grid cell, from the fluxes through its sides."""
    west, north = west_and_north(fx, fy)
    return fx - west + north - fy


def outflow(fx, fy):
    """Return the total outflow of each grid cell, from the fluxes through its sides."""
    west, north = west_and_north(fx, fy)
    return (
        np.maximum(fx, 0)
        + np.maximum(-west, 0)
        + np.maximum(north, 0)
        + np.maximum(-fy, 0)
    )


def upwind(fx, fy, s):
    """Return the value of s in the cell that the flux through each side comes from."""
    east, south = np.roll(s, -1, axis=-1), np.roll(s, -1, axis=-2)
    return np.where(fx > 0, s, east), np.where(fy > 0, south, s)


def get_grid_info(ds):
    """Return grid cell area and lenght of the sides."""
    dg = 111089.56  # [m] length of 1 degree latitude
    erad = 6.371e6  # [m] Earth radius

    latitude = ds.latitude.values
    longitude = ds.longitude.values
    dx_deg = np.abs(longitude[1] - longitude[0])  # [degrees]
    dy_deg = np.abs(latitude[1] - latitude[0])  # [degrees]

    # Calculate area
    lat_n = np.minimum(90.0, latitude + 0.5 * dy_deg)
    lat_s = np.maximum(-90.0, latitude - 0.5 * dy_deg)

    a = (
        np.pi
        / 180.0
        * erad**2
        * dx_deg
        * abs(np.sin(lat_s * np.pi / 180.0) - np.sin(lat_n * np.pi / 180.0))
    )

    # Calculate faces
    dy = dy_deg * dg  # [m] grid spacing in meridional direction
    dx_n_gridcell = dx_deg * dg * np.cos((latitude + dy_deg / 2) * np.pi / 180)
    dx_s_gridcell = dx_deg * dg * np.cos((latitude - dy_deg / 2) * np.pi / 180)
    dx = 0.5 * (dx_n_gridcell + dx_s_gridcell)  # [m] grid spacing in zonal direction
    return a, dy, dx[:, None]


def get_boundary(field, periodic=False):
    """Return a mask with 1 along the boundary and 0 in the interior."""
    boundary = np.ones_like(field, dtype=bool)
    # Mask interior
    if periodic:
        boundary[1:-1, :] = 0
    else:
        boundary[1:-1, 1:-1] = 0

    return boundary
