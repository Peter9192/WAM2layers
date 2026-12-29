"""Building blocks for scripts that prepare data for the tracking.

What we call `wam_input` is a dataset with the variables in the table below, on a regular grid.
All steps to make it from your own data are in the examples in `wam2layers/scripts`. If you
make it in another way, use `check_input` to verify that it follows our conventions.
"""

import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import __version__
from wam2layers.transport import calculate_fz
from wam2layers.utils.grid import add_bounds, get_grid_info, in_one_piece, is_global

logger = logging.getLogger(__name__)

# Units, lowest and highest value that we expect, and description
VARIABLES = {
    "s": ("kg m-2", 0, 100, "water in each layer"),
    "fx": ("kg m-1 s-1", -3000, 3000, "eastward transport of water in each layer"),
    "fy": ("kg m-1 s-1", -3000, 3000, "northward transport of water in each layer"),
    "precip": ("kg m-2 s-1", 0, 0.1, "precipitation, including dew"),
    "evap": ("kg m-2 s-1", 0, 0.002, "evaporation, without dew"),
    "fz": ("kg m-2 s-1", -1, 1, "transport of water from the upper to the lower layer"),
    "residual": (
        "kg m-2 s-1",
        -1,
        1,
        "water that appears without a cause in the input",
    ),
}
WITH_LAYERS = ["s", "fx", "fy"]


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
        position = position.where(lower.p > upper.p, 0)  # below the surface
        # One variable at a time, to save memory for global data
        q, u, v = (upper[x] + (lower[x] - upper[x]) * position for x in ["q", "u", "v"])
        water = q * (p1 - p0) / 9.80665  # kg m-2
        moving = {"s": water, "fx": water * u, "fy": water * v}
        # Missing values in the input stay missing, instead of counting as no water
        layers.append(xr.Dataset(moving).sum("level", skipna=False))
    return xr.concat(layers, pd.Index(["lower", "upper"], name="layer"))


def close_balance(layers: xr.Dataset) -> xr.Dataset:
    """Add the vertical flux, that follows from the water balance of both layers.

    Arguments:
        layers: s at each time, and averages over the interval that ends at that time: fx,
            fy, precip and evap. See VARIABLES for the units

    Returns:
        the same data, with fz (positive downward), residual (water that appears without a
        cause in the input) and time_bnds: the start and end of each interval
    """
    # The transport depends on the neighbours, also if a region is split in two in the data
    layers = in_one_piece(layers).transpose("layer", "time", "latitude", "longitude")
    area, dy, dx = get_grid_info(layers)
    times = layers.indexes["time"]
    step = times[1] - times[0]

    fz, residual = calculate_fz(
        layers.fx.values,
        layers.fy.values,
        layers.precip.values,
        layers.evap.values,
        s0=layers.s.shift(time=1).values,
        s1=layers.s.values,
        area=area[:, None],
        dy=dy,
        dx=dx,
        dt=step.total_seconds(),
        periodic_x=is_global(layers.longitude.values),
    )
    dims = layers.precip.dims
    bounds = np.stack([times - step, times], axis=1)
    return layers.assign(
        fz=(dims, fz), residual=(dims, residual), time_bnds=(("time", "bnds"), bounds)
    )


def apply_conventions(wam_input: xr.Dataset, title: str, source: str) -> xr.Dataset:
    """Return the data with standard longitudes, and a description of everything in it."""
    wam_input = wam_input[[*VARIABLES, "time_bnds"]]
    wam_input = ensure_longitude_range(wam_input)
    # The tracking reads plain arrays, so it relies on this order. This takes almost no time
    wam_input = wam_input.transpose("time", "layer", "latitude", "longitude", "bnds")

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
    for name, units in [("latitude", "degrees_north"), ("longitude", "degrees_east")]:
        wam_input[name].attrs = {"units": units, "standard_name": name}
    wam_input.time.attrs = {"standard_name": "time", "bounds": "time_bnds"}
    add_bounds(wam_input)

    wam_input.attrs = {
        "title": f"{title} preprocessed for use in WAM2layers",
        "source": source,
        "history": f"created on {datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} "
        f"using wam2layers version {__version__}.",
        "references": "doi.org/10.5281/zenodo.7010594, doi.org/10.5194/esd-5-471-2014",
        "Conventions": "CF-1.6",
    }
    return wam_input


def ensure_longitude_range(ds: xr.Dataset) -> xr.Dataset:
    """Return the data with longitudes from -180 to 180, because some data has 0 to 360."""
    longitude = (ds.longitude + 180) % 360 - 180
    return ds.assign_coords(longitude=longitude).sortby("longitude")


def check_input(wam_input: xr.Dataset) -> None:
    """Check that data follows the conventions of WAM2layers, so that you can track with it.

    - All variables of VARIABLES are there, with those units. The dimensions are time,
      latitude and longitude, and s, fx and fy also have a layer: "lower" and "upper"
    - s is the value at each time. All others are averages over the interval that ends at that
      time, and time_bnds has the start and end of that interval
    - Rain and evaporation are both positive, and dew is part of the rain
    - Latitude decreases and longitude increases from -180 to 180, both in equal steps. A
      region can have one gap, for example if it crosses the antimeridian
    - Nothing is missing, except for the fluxes at the very first time. The vertical flux and
      the residual are also missing at the edges of a region

    A wrong structure gives an error, and unusual values a warning. Not all mistakes can be
    found this way, so also look at the residual, see `log_balance`.
    """
    wrong, unusual, unknown = [], [], False
    for name, (units, lowest, highest, description) in VARIABLES.items():
        dims = ["time", "latitude", "longitude"] + ["layer"] * (name in WITH_LAYERS)
        if name not in wam_input or set(wam_input[name].dims) != set(dims):
            wrong.append(f"{name} ({description}) should exist, with dimensions {dims}")
            continue
        values = wam_input[name]
        if values.attrs.get("units") != units:
            wrong.append(f"{name} should have the attribute units, with '{units}'")

        low, high = float(values.min()), float(values.max())
        if low < lowest or high > highest:
            found = f"{name} is between {low:.3g} and {high:.3g} {units}"
            unusual.append(
                f"{found}, and we expect {lowest} to {highest}. Check the units and sign"
            )

        if name not in ["fz", "residual"]:  # these are also missing at the edges
            missing = values.isnull().mean([dim for dim in dims if dim != "time"])
            if ((missing > 0) & (missing < 1)).any() or (name == "s" and missing.any()):
                wrong.append(f"{name} has missing values")
            unknown |= missing == 1
    if np.any(unknown):  # for example, at the very start of a dataset
        times = unknown.time[unknown.values].dt.strftime("%Y-%m-%d %H:%M").values
        unusual.append(
            f"you can't track through the intervals before {', '.join(times)}"
        )

    if "layer" in wam_input and list(wam_input.layer.values) != ["lower", "upper"]:
        wrong.append("the layers should be 'lower' and 'upper', in that order")

    # Climate models can have latitudes with steps that differ by almost 1%
    latitude, longitude = wam_input.latitude.values, wam_input.longitude.values
    steps = -np.diff(latitude)
    if (steps <= 0).any() or np.ptp(steps) > 0.01 * steps.mean():
        wrong.append("latitude should decrease in equal steps")
    steps = np.diff(longitude, append=longitude[0] + 360)
    if (steps <= 0).any() or (abs(longitude) > 180).any():
        wrong.append("longitude should increase, and be between -180 and 180")
    elif (steps > 1.01 * steps.min()).sum() > 1:  # one gap: the rest of the world
        wrong.append("longitude should have equal steps")

    times = wam_input.time.values
    if len(set(np.diff(times))) > 1:
        wrong.append("time should have equal steps")
    if "time_bnds" not in wam_input:
        wrong.append("time_bnds should exist")
    else:
        start, end = wam_input.time_bnds.transpose("time", "bnds").values.T
        if (end != times).any() or (start[1:] != times[:-1]).any():
            wrong.append(
                "each interval in time_bnds should end at time, and start at the last"
            )

    if unusual:
        logger.warning(f"Unusual input: {'; '.join(unusual)}")
    if wrong:
        raise ValueError(f"This input can't be used: {'; '.join(wrong)}")


def log_balance(wam_input: xr.Dataset) -> None:
    """Log how much water appears and vanishes, without a cause in the input."""
    residual = wam_input.residual
    known = residual.notnull()  # not at the edges, or at the very first time
    if not known.any():
        return
    area = xr.DataArray(get_grid_info(wam_input)[0], {"latitude": wam_input.latitude})
    seconds = (wam_input.time_bnds[0, 1] - wam_input.time_bnds[0, 0]).dt.total_seconds()
    appears, vanishes, rain = (
        float(term.weighted(area).mean() * seconds)
        for term in [
            residual.clip(min=0),
            -residual.clip(max=0),
            wam_input.precip.where(known),
        ]
    )
    logger.info(
        "Water balance, average over the domain in mm per interval: "
        f"{appears:.3g} appears without a cause in the input, {vanishes:.3g} vanishes, "
        f"net {appears - vanishes:+.3g}. For comparison: {rain:.3g} rain"
    )


def write_day(
    wam_input: xr.Dataset, output: str | Path, calendar: str | None = None
) -> None:
    """Write a file with one day of input for the tracking.

    The calendar should be the same as in the config for the tracking. By default it is that
    of the data, and "proleptic_gregorian" for times of numpy.
    """
    day = wam_input.time.dt.strftime("%Y-%m-%d").values[0]
    file = Path(output) / f"{day}_fluxes_storages.nc"
    file.parent.mkdir(exist_ok=True, parents=True)
    encoding = {name: {"zlib": True} for name in VARIABLES}
    calendar = calendar or wam_input.time.dt.calendar
    encoding["time"] = {"units": "seconds since 1900-01-01", "calendar": calendar}
    wam_input.to_netcdf(file, encoding=encoding, unlimited_dims=["time"])
    logger.info(f"Wrote {file}")
