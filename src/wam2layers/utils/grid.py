"""Functionality related to the grid."""

import numpy as np
import xarray as xr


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
