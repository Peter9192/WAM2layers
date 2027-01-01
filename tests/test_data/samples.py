"""Small samples of the original data of each dataset, for test_datasets.py. All is made up.

The atmosphere is one that we know exactly. The wind turns around a tilted axis, as if the air is
solid: so no air piles up anywhere, and water only moves. Everywhere, it rains 5 mm per day and
6 mm evaporates. There are two days, and the grid has steps of about 1 degree.

Each function writes the files as `download` does, with the names, units, signs and levels of that
dataset. They return nothing.
"""

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.datasets import arco_era5, era5

START, HALFWAY, END = "2021-07-10", "2021-07-11", "2021-07-12"
BOX = (-2, 44, 14, 56)
RAIN, EVAPORATION = 5 / 86400, 6 / 86400  # kg m-2 s-1
PRESSURE = 1e5  # at the surface [Pa]
LATITUDE = xr.DataArray(np.arange(58, 41, -1.0), dims="latitude")
LONGITUDE = xr.DataArray(np.arange(-5, 18, 1.0), dims="longitude")


def atmosphere(time, latitude=LATITUDE, longitude=LONGITUDE):
    """Return u and v [m s-1] and q [kg kg-1] at some times and places, for all levels."""
    hours = (time - pd.Timestamp(START)) / pd.Timedelta("1h")
    lat, lon = np.radians(latitude), np.radians(longitude)
    speed = 12.0  # m s-1, at the equator of the axis
    axis = np.radians(50), np.radians(100)  # latitude and longitude where it comes out
    x, y, z = np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)
    ax, ay = np.cos(axis[0]) * np.cos(axis[1]), np.cos(axis[0]) * np.sin(axis[1])
    az = np.sin(axis[0])
    # The wind is the axis times the position; east and north are the directions of u and v
    wx, wy, wz = ay * z - az * y, az * x - ax * z, ax * y - ay * x
    u = speed * (-np.sin(lon) * wx + np.cos(lon) * wy)
    v = speed * (np.cos(lat) * wz)
    v = v - speed * np.sin(lat) * (np.cos(lon) * wx + np.sin(lon) * wy)

    # Where this air was at the start: turn back around the axis (formula of Rodrigues)
    angle = -speed * hours * 3600 / 6.371e6
    along = (ax * x + ay * y + az * z) * (1 - np.cos(angle))
    x0 = x * np.cos(angle) + wx * np.sin(angle) + ax * along
    y0 = y * np.cos(angle) + wy * np.sin(angle) + ay * along
    z0 = z * np.cos(angle) + wz * np.sin(angle) + az * along
    q = 0.004 + 0.001 * np.sin(20 * x0) * np.cos(20 * y0 + 15 * z0)
    q = q + (EVAPORATION - RAIN) * hours * 3600 * 9.80665 / PRESSURE
    return xr.Dataset({"u": u, "v": v, "q": q})


def write_era5(folder):
    """Rain and evaporation are totals in m, and evaporation is negative."""
    grid = {"latitude": LATITUDE.values, "longitude": LONGITUDE.values}
    for day in pd.date_range(START, END):
        hours = pd.date_range(day, periods=24, freq="1h")
        air = xr.concat([atmosphere(time) for time in hours], "valid_time")
        air = air.assign_coords(grid | {"valid_time": hours}).astype("float32")
        ones = xr.ones_like(air.q)
        surface = {
            "sp": ones * PRESSURE,
            "tcw": air.q
            * PRESSURE
            / 9.80665,  # only vapour, because there are no clouds
            "tp": ones * RAIN * 3600 / 1000,
            "e": ones * -EVAPORATION * 3600 / 1000,
        }
        for name, data in surface.items():
            file = era5.file_name(f"{folder}/{era5.FILES}", day, name)
            data.rename(name).to_netcdf(file)
        for name in ["u", "v", "q"]:
            data = air[name].expand_dims(model_level=era5.LEVELS, axis=1)
            file = era5.file_name(f"{folder}/{era5.FILES}", day, name, "_ml")
            data.rename(name).to_netcdf(file)


def write_arco_era5(folder):
    """The same, but with other names, and on pressure levels, also below the surface."""
    grid = {"latitude": LATITUDE.values, "longitude": LONGITUDE.values}
    for time in pd.date_range(START, END, freq="1h"):
        air = atmosphere(time).assign_coords(grid).expand_dims(time=[time])
        profiles = air.expand_dims(
            level=[1, 100, 300, 500, 700, 850, 925, 1000], axis=1
        )
        ones = xr.ones_like(air.q)
        vapour = air.q * PRESSURE / (0.62198 + 0.37802 * air.q)  # Pa
        log = np.log(vapour / 611.21)  # dew point: the formula of Teten, the other way
        surface = {
            "u10": air.u,
            "v10": air.v,
            "d2m": 273.15 + 240.96 * log / (17.502 - log),
            "sp": ones * PRESSURE,
            "tcw": air.q * PRESSURE / 9.80665,
            "tp": ones * RAIN * 3600 / 1000,
            "e": ones * -EVAPORATION * 3600 / 1000,
        }
        names = {new: old for old, new in arco_era5.NAMES.items()}
        data = profiles.assign(surface).rename(names).astype("float32")
        data.to_netcdf(f"{folder}/{time:{arco_era5.FILE}}")
