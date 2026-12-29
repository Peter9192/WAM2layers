"""Functionality related to the grid."""

import numpy as np
import xarray as xr


def stagger_x(fx, periodic_x=False):
    """Interpolate f to the grid cell interfaces.

    Only the values at the interior interfaces are returned, except when
    periodic is True. In that case, the same value is inserted at both the east
    and west interfaces.

    Arguments:
        fx: 2d array of shape [M, N]
    Returns:
        2d array of shape [M-2, N-1] or [M-2, N+1] when periodic_x = True
    """
    if not periodic_x:
        return 0.5 * (fx[:, :-1] + fx[:, 1:])[1:-1, :]

    ny, nx = fx.shape
    fx_new = np.zeros((ny, nx + 1))
    fx_new[:, 1:-1] = 0.5 * (fx[:, :-1] + fx[:, 1:])
    fx_new[:, 0] = 0.5 * (fx[:, 0] + fx[:, -1])
    fx_new[:, -1] = 0.5 * (fx[:, 0] + fx[:, -1])
    return fx_new[1:-1, :]


def stagger_y(fy, periodic_x=False):
    """Interpolate fy to the grid cell interfaces.
    Only the values at the interior interfaces are returned
    Arguments:
        fy: 2d array of shape [M, N]
    Returns:
        2d array of shape [M-1, N-2] or [M-1, N] when periodic_x = True
    """
    if periodic_x:
        return 0.5 * (fy[:-1, :] + fy[1:, :])
    return 0.5 * (fy[:-1, :] + fy[1:, :])[:, 1:-1]


def get_grid_info(ds):
    """Return grid cell area and lenght of the sides."""
    dg = 111089.56  # [m] length of 1 degree latitude
    erad = 6.371e6  # [m] Earth radius

    latitude = ds.latitude.values
    longitude = ds.longitude.values
    dx_deg = (longitude[1] - longitude[0]) % 360  # [degrees], also from 180 to -179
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


def is_global(longitude):
    """Return whether the grid goes all around the world."""
    step = (longitude[1] - longitude[0]) % 360  # also from 180 to -179
    return bool(len(longitude) * step > 360 - step / 2)


def in_one_piece(ds):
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


def get_boundary(field, periodic=False):
    """Return a mask with 1 along the boundary and 0 in the interior."""
    boundary = np.ones_like(field, dtype=bool)
    # Mask interior
    if periodic:
        boundary[1:-1, :] = 0
    else:
        boundary[1:-1, 1:-1] = 0

    return boundary


def add_bounds(ds: xr.Dataset) -> None:
    """Infer the lat and lon bounds and add to the dataset (in-place)."""
    lats = ds["latitude"].to_numpy()
    lons = ds["longitude"].to_numpy()
    res_lat = np.median(np.diff(lats))  # infer resolution
    res_lon = np.median(np.diff(lons))

    ds["latitude_bnds"] = (
        ("latitude", "bnds"),
        np.array((lats - res_lat / 2, lats + res_lat / 2)).T,
    )
    ds["longitude_bnds"] = (
        ("longitude", "bnds"),
        np.array((lons - res_lon / 2, lons + res_lon / 2)).T,
    )
