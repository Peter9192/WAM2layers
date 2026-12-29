"""What the scripts for all datasets have in common.

Every script makes `layers`: a dataset with the water in two layers of the atmosphere, and what
moves it. VARIABLES is the specification. Check yours with `check_layers`.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Units, lowest and highest plausible value, and description
VARIABLES = {
    "s": ("kg m-2", 0, 100, "water in each layer"),
    "fx": ("kg m-1 s-1", -3000, 3000, "eastward transport of water in each layer"),
    "fy": ("kg m-1 s-1", -3000, 3000, "northward transport of water in each layer"),
    "precip": ("kg m-2 s-1", 0, 0.1, "precipitation, including dew"),
    "evap": ("kg m-2 s-1", 0, 0.002, "evaporation, without dew"),
    "fz": ("kg m-2 s-1", None, None, "transport from the upper to the lower layer"),
    "residual": ("kg m-2 s-1", None, None, "water that appears without a cause"),
}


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

    # Between two points, all values are a straight line. Each layer has a part of that line
    upper, lower = points.isel(level=slice(None, -1)), points.isel(level=slice(1, None))
    layers = []
    for bottom, ceiling in [(surface.p, boundary), (boundary, 0)]:  # lower layer first
        p0, p1 = upper.p.clip(ceiling, bottom), lower.p.clip(ceiling, bottom)
        position = ((p0 + p1) / 2 - upper.p) / (lower.p - upper.p)  # of the middle
        # One variable at a time, to save memory for global data
        q, u, v = (upper[x] + (lower[x] - upper[x]) * position for x in ["q", "u", "v"])
        water = q * (p1 - p0) / 9.80665  # kg m-2
        moving = {"s": water, "fx": water * u, "fy": water * v}
        layers.append(xr.Dataset(moving).sum("level"))
    return xr.concat(layers, pd.Index(["lower", "upper"], name="layer"))


def check_layers(layers: xr.Dataset) -> None:
    """Check that the layers follow the conventions of WAM2layers.

    - s, fx and fy are values at each time, with dimensions time, layer, latitude, longitude
    - precip and evap are averages over the interval that ends at each time, and positive
    - the lower layer comes first
    - latitude decreases and longitude increases, both in equal steps
    - nothing is missing

    A wrong structure gives an error, and unusual values a warning. If you are sure that your
    data is right, leave out this check.
    """
    wrong, unusual = [], []
    for name in ["s", "fx", "fy", "precip", "evap"]:
        units, lowest, highest, description = VARIABLES[name]
        dims = ["time", "latitude", "longitude"]
        dims += ["layer"] if name in ["s", "fx", "fy"] else []
        if name not in layers or set(layers[name].dims) != set(dims):
            wrong.append(f"{name} ({description}) should exist, with dimensions {dims}")
            continue
        values = layers[name]
        if name in ["precip", "evap"]:  # the interval before the first time isn't used
            values = values.isel(time=slice(1, None))
        if missing := int(values.isnull().sum()):
            wrong.append(f"{name} has {missing} missing values")
        low, high = float(values.min()), float(values.max())
        if low < lowest or high > highest:
            found = f"{name} is between {low:.3g} and {high:.3g} {units}"
            unusual.append(f"{found}, and we expect {lowest} to {highest}")

    if "layer" not in layers or list(layers.layer.values) != ["lower", "upper"]:
        wrong.append("the layers should be 'lower' and 'upper', in that order")
    for name, sign in [("latitude", -1), ("longitude", 1)]:
        steps = sign * np.diff(layers[name])
        if (steps <= 0).any():
            wrong.append(f"{name} should {'increase' if sign > 0 else 'decrease'}")
        elif (
            np.ptp(steps) > 0.01 * steps.mean()
        ):  # climate models are not exactly equal
            wrong.append(f"{name} should have equal steps")

    if wrong:
        raise ValueError(f"These layers can't be used: {'; '.join(wrong)}")
    if unusual:
        warnings.warn(f"Check the units and signs: {'; '.join(unusual)}", stacklevel=2)


def net_outflow(fx: xr.DataArray, fy: xr.DataArray) -> xr.DataArray:
    """Return the water that leaves each grid cell, minus what enters it [kg m-2 s-1].

    Arguments:
        fx, fy: transport eastward and northward [kg m-1 s-1]

    Cells at the edge have a neighbour that we don't know: NaN.
    """
    # Size of the grid cells
    dlat = abs(float(fx.latitude[1] - fx.latitude[0]))
    dlon = float(fx.longitude[1] - fx.longitude[0])
    north = np.radians(np.minimum(fx.latitude + dlat / 2, 90))
    south = np.radians(np.maximum(fx.latitude - dlat / 2, -90))
    area = 6.371e6**2 * np.radians(dlon) * (np.sin(north) - np.sin(south))  # m2
    dy = 111089.56 * dlat  # m
    dx = 111089.56 * dlon * (np.cos(north) + np.cos(south)) / 2

    # Total through the side of a cell [kg s-1], and then the difference between the sides
    fx, fy = fx * dy, fy * dx
    whole_world = fx.longitude.size * dlon > 360 - dlon / 2
    neighbour = fx.roll if whole_world else fx.shift
    eastward = (neighbour(longitude=-1) - neighbour(longitude=1)) / 2
    northward = (fy.shift(latitude=1) - fy.shift(latitude=-1)) / 2  # latitude decreases
    return (eastward + northward) / area


def close_balance(layers: xr.Dataset) -> xr.Dataset:
    """Add the vertical flux, that follows from the water balance of both layers.

    Arguments:
        layers: s at each time, and averages over the interval that ends at that time: fx,
            fy, precip and evap. See VARIABLES for the units

    Returns:
        the same data, with fz (positive downward), residual (water that appears without a
        cause in the input) and time_bnds: the start and end of each interval
    """
    times = layers.indexes["time"]
    step = times[1] - times[0]
    before = layers.s.shift(time=1)

    # change = evaporation - rain - outflow + vertical flux, for each layer. Rain comes from
    # both layers in proportion to their water
    mean = (before + layers.s) / 2
    rain = layers.precip * mean / mean.sum("layer")
    evap = layers.evap.where(layers.layer == "lower", 0)
    change = (layers.s - before) / step.total_seconds()
    unexplained = change - evap + rain + net_outflow(layers.fx, layers.fy)

    # The balance never closes completely. We divide the residual over both layers in
    # proportion to their water, and then the vertical flux follows from the lower layer
    residual = unexplained.sum("layer", skipna=False)
    share = layers.s / layers.s.sum("layer")
    fz = (unexplained - share * residual).sel(layer="lower", drop=True)

    bounds = (("time", "bnds"), np.stack([times - step, times], axis=1))
    return layers.assign(fz=fz, residual=residual, time_bnds=bounds)


def write_day(wam_input: xr.Dataset, output: str, title: str) -> None:
    """Write a file with one day of input for the tracking, and describe what is in it."""
    longitude = (wam_input.longitude + 180) % 360 - 180  # some data has 0 to 360
    wam_input = wam_input.assign_coords(longitude=longitude).sortby("longitude")
    wam_input = wam_input.transpose("time", "layer", "latitude", "longitude", "bnds")

    wam_input.attrs = {"title": f"{title} for WAM2layers", "Conventions": "CF-1.6"}
    wam_input.time.attrs = {"standard_name": "time", "bounds": "time_bnds"}
    for name, (units, _, _, description) in VARIABLES.items():
        valid = (
            "at this time" if name == "s" else "average over the interval in time_bnds"
        )
        wam_input[name] = wam_input[name].astype("float32")
        wam_input[name].attrs = {
            "units": units,
            "long_name": description,
            "cell_methods": "time: point" if name == "s" else "time: mean",
            "description": f"{description}, {valid}".capitalize(),
        }

    Path(output).mkdir(exist_ok=True, parents=True)
    file = f"{output}/{wam_input.time.dt.strftime('%Y-%m-%d').values[0]}_fluxes_storages.nc"
    wam_input.to_netcdf(file, encoding={name: {"zlib": True} for name in VARIABLES})
    print("Wrote", file)
