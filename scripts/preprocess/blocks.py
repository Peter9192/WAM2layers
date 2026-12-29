"""What the flat scripts have in common: candidates for the core of WAM2layers."""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def points_to_layers(
    levels: xr.Dataset, surface: xr.Dataset, boundary: xr.DataArray
) -> xr.Dataset:
    """Integrate values on pressure levels to two layers.

    Arguments:
        levels: q [kg kg-1], u and v [m s-1], with coordinate level [Pa]
        surface: the same at the surface, and the surface pressure p [Pa]
        boundary: pressure at the boundary between the layers [Pa]

    Returns:
        s: water in each layer [kg m-2]
        fx, fy: transport of that water with the wind [kg m-1 s-1]
    """
    # Add the top of the atmosphere (no water, same wind as the highest level) and the surface.
    # Levels below the surface get the values at the surface, so they have no thickness
    levels = levels.sortby("level")  # from the top down
    points = levels.assign(p=levels.level).where(levels.level < surface.p, surface)
    top = levels.isel(level=0, drop=True).assign(p=0 * surface.p)
    top["q"] = 0 * top.q
    points = xr.concat([top, points.drop_vars("level"), surface], "level")
    points = points.chunk(level=-1)

    # Between two points, all values are a straight line. Each layer has a part of that line
    upper, lower = points.isel(level=slice(None, -1)), points.isel(level=slice(1, None))
    layers = []
    for bottom, ceiling in [(surface.p, boundary), (boundary, 0)]:  # lower layer first
        p0, p1 = upper.p.clip(ceiling, bottom), lower.p.clip(ceiling, bottom)
        position = ((p0 + p1) / 2 - upper.p) / (lower.p - upper.p)  # of the middle
        middle = upper + (lower - upper) * position
        water = middle.q * (p1 - p0) / 9.80665  # kg m-2
        moving = {"s": water, "fx": water * middle.u, "fy": water * middle.v}
        layers.append(xr.Dataset(moving).sum("level"))
    return xr.concat(layers, pd.Index(["lower", "upper"], name="layer"))


def close_balance(data: xr.Dataset) -> xr.Dataset:
    """Add the vertical flux, that follows from the water balance of both layers.

    Arguments:
        data: s [kg m-2] at each time, and averages over the interval that ends at that time:
            fx, fy [kg m-1 s-1], precip and evap [kg m-2 s-1]

    Returns:
        the same data, with fz (positive downward) and residual [kg m-2 s-1]: water that
        appears without a cause in the input
    """
    # What leaves each grid cell with the wind, minus what enters it. Cells at the edge have a
    # neighbour that we don't know: NaN. Latitude decreases, so the next row is south
    radians = np.pi / 180
    dlat = abs(float(data.latitude[1] - data.latitude[0]))
    dlon = float(data.longitude[1] - data.longitude[0]) % 360
    north = np.minimum(data.latitude + dlat / 2, 90) * radians
    south = np.maximum(data.latitude - dlat / 2, -90) * radians
    area = 6.371e6**2 * dlon * radians * (np.sin(north) - np.sin(south))  # m2
    dy = 111089.56 * dlat  # m
    dx = 111089.56 * dlon * (np.cos(north) + np.cos(south)) / 2
    whole_world = data.longitude.size * dlon > 360 - dlon / 2
    neighbour = data.fx.roll if whole_world else data.fx.shift
    outflow_x = (neighbour(longitude=-1) - neighbour(longitude=1)) / 2 * dy / area
    fy_dx = data.fy * dx
    outflow_y = (fy_dx.shift(latitude=1) - fy_dx.shift(latitude=-1)) / 2 / area

    # change = evaporation - rain - outflow + vertical flux, for each layer. Rain comes from
    # both layers in proportion to their water
    before = data.s.shift(time=1)
    seconds = data.time.diff("time").dt.total_seconds().reindex(time=data.time)
    mean = (before + data.s) / 2
    rain = data.precip * mean / mean.sum("layer")
    unexplained = (data.s - before) / seconds + outflow_x + outflow_y + rain
    unexplained = unexplained - data.evap.where(unexplained.layer == "lower", 0)

    # The balance never closes completely. We divide the residual over both layers in
    # proportion to their water, and then the vertical flux follows from the lower layer
    residual = unexplained.sum("layer", skipna=False)
    share = data.s / data.s.sum("layer")
    fz = (unexplained - share * residual).sel(layer="lower", drop=True)
    return data.assign(fz=fz, residual=residual)


def write_days(data: xr.Dataset, output: str) -> None:
    """Write a file for each day. Only now, all data is read and calculated."""
    units = {"s": "kg m-2", "fx": "kg m-1 s-1", "fy": "kg m-1 s-1"}
    for name in data.data_vars:
        data[name].attrs = {"units": units.get(name, "kg m-2 s-1")}
    longitude = (data.longitude + 180) % 360 - 180  # some data has 0 to 360
    data = data.assign_coords(longitude=longitude).sortby("longitude")
    data = data.transpose("time", "layer", "latitude", "longitude").astype("float32")
    Path(output).mkdir(exist_ok=True, parents=True)
    for day, hours in data.groupby(data.time.dt.strftime("%Y-%m-%d")):
        print(day)
        compress = {name: {"zlib": True} for name in hours.data_vars}
        file = f"{output}/{day}_fluxes_storages.nc"
        hours.to_netcdf(file, encoding=compress)
