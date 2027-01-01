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

from wam2layers.datasets import arco_era5, cerra, era5, jra3q, merra2
from wam2layers.utils.grid import turn_to_north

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


def lambert_grid(size=5500, rows=250, columns=250, centre=(0, 0)):
    """Return the latitude and longitude of a grid on a flat map: a Lambert projection.

    The map touches the earth at 50 degrees north, and north is up at 8 degrees east. The formulas
    are from Snyder (1987), Map projections, https://doi.org/10.3133/pp1395, page 107.

    Arguments:
        size: of the grid cells [m]
        rows, columns: how many. The first row is in the north
        centre: of the grid, on the map: x and y [m] from 8 degrees east, 50 degrees north
    """
    x = centre[0] + size * (np.arange(columns) - (columns - 1) / 2)
    y = centre[1] - size * (np.arange(rows) - (rows - 1) / 2)
    x, y = np.meshgrid(x, y)
    radius, touches = 6.371e6, np.radians(50)
    n = np.sin(touches)
    factor = np.cos(touches) * np.tan(np.pi / 4 + touches / 2) ** n / n
    middle = radius * factor / np.tan(np.pi / 4 + touches / 2) ** n
    distance, angle = np.hypot(x, middle - y), np.arctan2(x, middle - y)
    latitude = 2 * np.arctan((radius * factor / distance) ** (1 / n)) - np.pi / 2
    longitude = np.radians(8) + angle / n
    dims = ["y", "x"]
    coords = {
        "latitude": (dims, np.degrees(latitude)),
        "longitude": (dims, np.degrees(longitude)),
    }
    return xr.Dataset(coords=coords)


def turn_to_grid(u, v):
    """Return the wind along the rows and columns of a grid, from that to the east and north."""
    x, y = turn_to_north(xr.ones_like(u), xr.zeros_like(u))  # direction of the rows
    return u * x + v * y, v * x - u * y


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


def write_jra3q(folder):
    """Values every 6 hours, on levels from the surface upward. Rain has the start of each hour."""
    grid = {"latitude": LATITUDE.values, "longitude": LONGITUDE.values}
    a, b = [0, 0, 9000, 0], [1, 0.8, 0.3, 0]  # of the edges of three levels
    for day in pd.date_range(START, END):
        times = pd.date_range(day, periods=4, freq="6h")
        air = xr.concat([atmosphere(time) for time in times], "time")
        air = air.assign_coords(grid | {"time": times}).expand_dims(hybrid_level=3)
        hours = pd.date_range(day, periods=24, freq="1h", name="hour")
        ones = xr.ones_like(air.q.isel(time=0, hybrid_level=0, drop=True))
        surface = {
            "sp": xr.ones_like(air.q.isel(hybrid_level=0)) * PRESSURE,
            "tp": ones.expand_dims(hour=hours) * RAIN,
            "e": ones.expand_dims(hour=hours) * EVAPORATION,
            "a": ("hybrid_half_level", a),
            "b": ("hybrid_half_level", b),
        }
        air.assign(surface).to_netcdf(f"{folder}/{day:{jra3q.FILE}}")


def write_merra2(folder):
    """Values at a time and averages, on levels from the top down. It starts in the south."""
    grid = {"lat": LATITUDE.values[::-1], "lon": LONGITUDE.values}
    thickness = xr.DataArray(
        [39999.0, 30000.0, 30000.0], dims="lev"
    )  # and 1 Pa above it

    def sample(times):
        air = xr.concat([atmosphere(time) for time in times], "time")
        air = air.isel(latitude=slice(None, None, -1))
        air = air.rename(latitude="lat", longitude="lon", u="U", v="V", q="QV")
        air = air.assign_coords(grid | {"time": times}).expand_dims(lev=3)
        return air.assign(DELP=thickness * xr.ones_like(air.QV))

    for day in pd.date_range(START, END):
        times = pd.date_range(day, periods=8, freq="3h")
        hours = pd.date_range(day, periods=24, freq="1h")
        ones = xr.ones_like(sample(hours).QV.isel(lev=0))
        parts = {
            "moments": sample(times)[["QV", "DELP"]],
            "averages": sample(times + pd.Timedelta("90min")),
            "surface": xr.Dataset({"PRECTOT": ones * RAIN, "EVAP": ones * EVAPORATION}),
        }
        parts["surface"]["time"] = hours + pd.Timedelta("30min")
        for part, data in parts.items():
            data.to_netcdf(f"{folder}/{merra2.FILE.format(day=day, part=part)}")


def write_cerra(folder):
    """On a flat map, with the wind along the rows and columns. Rain is a total over 3 hours.

    Evaporation is negative.
    """
    grid = lambert_grid(size=100_000, rows=16, columns=17, centre=(-1e5, 0))
    levels = [2, 40, 60, 80, 100]
    for day in pd.date_range(START, END):
        times = pd.date_range(day, periods=8, freq="3h")
        air = [atmosphere(time, grid.latitude, grid.longitude) for time in times]
        air = xr.concat(air, "time").assign_coords(time=times)
        u, v = zip(
            *(turn_to_grid(x.u, x.v) for _, x in air.groupby("time")), strict=True
        )
        air = air.assign(u=xr.concat(u, "time"), v=xr.concat(v, "time"))
        ones = xr.ones_like(air.q)
        surface = {
            "sp": ones * PRESSURE,
            "tp": ones.rename(time="forecast") * RAIN * 3 * 3600,
            "eva": ones.rename(time="forecast") * -EVAPORATION * 3 * 3600,
            "a": ("edge", np.zeros(107)),
            "b": ("edge", np.linspace(0, 1, 107)),
        }
        data = air.expand_dims(level=levels).assign(surface)
        data.to_netcdf(f"{folder}/{day:{cerra.FILE}}")
