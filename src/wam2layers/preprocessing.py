"""Building blocks for scripts that prepare data for the tracking.

What we call `wam_input` is a dataset with the variables in `INPUT_VARIABLES`, on a regular grid.
All steps to make it from your own data are in the examples in `wam2layers/datasets`. If you
make it in another way, use `check_input` to verify that it follows our conventions.
"""

import logging
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import __version__
from wam2layers.checks import check_input
from wam2layers.provenance import CITE_US
from wam2layers.reference.variables import INPUT_VARIABLES
from wam2layers.transport import calculate_fz
from wam2layers.utils.calendar import as_cftime
from wam2layers.utils.grid import (
    add_bounds,
    ensure_longitude_range,
    get_cell_sizes,
    get_dims,
    in_one_piece,
    is_global,
    is_projected,
)

logger = logging.getLogger(__name__)

__all__ = [
    "apply_conventions",
    "average_transport",
    "check_input",
    "check_period",
    "close_balance",
    "humidity_from_dew_point",
    "levels_to_layers",
    "log_balance",
    "points_to_layers",
    "run_in_parallel",
    "to_layers",
    "write_day",
]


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


def levels_to_layers(
    levels: xr.Dataset, top: xr.DataArray, bottom: xr.DataArray, boundary: xr.DataArray
) -> xr.Dataset:
    """Integrate averages of model levels to two layers.

    If the boundary between the layers is halfway a level, each layer gets a part of that level.

    Arguments:
        levels: q [kg kg-1], u and v [m s-1], as averages of each level
        top, bottom: pressure at the top and bottom of each level [Pa]
        boundary: pressure at the boundary between the layers [Pa]

    Returns:
        s: water in each layer [kg m-2]
        fx, fy: transport of that water with the wind [kg m-1 s-1]
    """
    lower = bottom.clip(min=boundary) - top.clip(min=boundary)
    upper = bottom.clip(max=boundary) - top.clip(max=boundary)
    layers = []
    for thickness in [lower, upper]:
        water = levels.q * thickness / 9.80665  # kg m-2
        moving = {"s": water, "fx": water * levels.u, "fy": water * levels.v}
        # Missing values in the input stay missing, instead of counting as no water
        layers.append(xr.Dataset(moving).sum("level", skipna=False))
    return xr.concat(layers, pd.Index(["lower", "upper"], name="layer"))


def to_layers(on_levels: xr.Dataset, boundary: tuple[float, float] | int) -> xr.Dataset:
    """Integrate data in the format of `standardize` to two layers.

    Arguments:
        on_levels: what the `load` of each dataset returns: q [kg kg-1], u and v [m s-1] on
            levels, sp [Pa], and precip and evap [kg m-2 s-1]. And one of these two:
            - averages of model levels have top and bottom: the pressure at their edges [Pa]
            - values at a fixed pressure have q_surface, u_surface and v_surface, and the
              coordinate level is that pressure [Pa]
            With tcw [kg m-2], the liquid water and ice are added in proportion to the vapour
        boundary: between the layers, as a factor of the surface pressure and an offset [Pa].
            Or the number of the lowest level in the upper layer

    Returns:
        s, fx and fy of each layer, and precip and evap
    """
    if isinstance(boundary, int):
        in_upper_layer = on_levels.level <= boundary
        pressure = on_levels.bottom.sel(level=in_upper_layer).isel(level=-1, drop=True)
    else:
        factor, offset = boundary
        pressure = factor * on_levels.sp + offset

    wind_and_humidity = on_levels[["u", "v", "q"]]
    if "top" in on_levels:
        layers = levels_to_layers(
            wind_and_humidity, on_levels.top, on_levels.bottom, pressure
        )
    else:
        surface = {name: on_levels[f"{name}_surface"] for name in ["u", "v", "q"]}
        surface = xr.Dataset(surface | {"p": on_levels.sp})
        layers = points_to_layers(wind_and_humidity, surface, pressure)
    if "tcw" in on_levels:
        layers = layers * (on_levels.tcw / layers.s.sum("layer"))
    return layers.assign(precip=on_levels.precip, evap=on_levels.evap)


def average_transport(layers: xr.Dataset) -> xr.Dataset:
    """Replace fx and fy by their average between two times.

    Only for data with the wind at one moment. We know it at the start and end of each
    interval, so the mean of those is an estimate. The first time has no start: NaN.
    """
    fx = (layers.fx + layers.fx.shift(time=1)) / 2
    fy = (layers.fy + layers.fy.shift(time=1)) / 2
    return layers.assign(fx=fx, fy=fy)


def humidity_from_dew_point(dew_point: xr.DataArray, pressure: xr.DataArray):
    """Return the humidity [kg kg-1] from the dew point [K] and pressure [Pa].

    This is the formula of Teten, as in the IFS.
    """
    celsius = dew_point - 273.15
    vapour = 611.21 * np.exp(17.502 * celsius / (celsius + 240.96))  # Pa
    ratio = 287.0597 / 461.5250  # gas constants of dry air and water vapour
    return ratio * vapour / (pressure - (1 - ratio) * vapour)


def close_balance(layers: xr.Dataset) -> xr.Dataset:
    """Add the vertical flux, that follows from the water balance of both layers.

    Arguments:
        layers: s at each time, and averages over the interval that ends at that time: fx,
            fy, precip and evap. See INPUT_VARIABLES for the units

    Returns:
        the same data, with fz (positive downward), residual (water that appears without a
        cause in the input) and time_bnds: the start and end of each interval
    """
    # The transport depends on the neighbours, also if a region is split in two in the data
    if not is_projected(layers) and layers.latitude[0] < layers.latitude[-1]:
        # Some data starts in the south
        layers = layers.isel(latitude=slice(None, None, -1))
    layers = in_one_piece(layers).transpose("layer", "time", *get_dims(layers))
    area, dy, dx = get_cell_sizes(layers)
    times = layers.indexes["time"]
    step = times[1] - times[0]

    # One interval at a time, to save memory for global data
    s0, s1 = layers.s.shift(time=1).values, layers.s.values
    fx, fy = layers.fx.values, layers.fy.values
    precip, evap = layers.precip.values, layers.evap.values
    intervals = [
        calculate_fz(
            fx[:, i],
            fy[:, i],
            precip[i],
            evap[i],
            s0=s0[:, i],
            s1=s1[:, i],
            area=area,
            dy=dy,
            dx=dx,
            dt=step.total_seconds(),
            periodic_x=is_global(layers.longitude.values),
        )
        for i in range(len(times))
    ]
    fz, residual = np.stack(intervals, axis=1)
    dims = layers.precip.dims
    bounds = np.stack([times - step, times], axis=1)
    return layers.assign(
        fz=(dims, fz), residual=(dims, residual), time_bnds=(("time", "bnds"), bounds)
    )


def apply_conventions(
    wam_input: xr.Dataset, title: str, credit: dict[str, str], history: str = ""
) -> xr.Dataset:
    """Return the data with standard longitudes, and a description of everything in it.

    Arguments:
        wam_input: with all variables in INPUT_VARIABLES, and time_bnds
        title: name of the original data
        credit: what the licence of the original data asks for, see `CREDIT` in provenance.py:
            the source, references (what to cite), license, and acknowledgement (a text to
            include word for word, if any)
        history: how this data was made, with a line for each step. See `describe_step`
    """
    # First to float32, because that saves memory for global data
    data = wam_input[[*INPUT_VARIABLES]].astype("float32")
    wam_input = data.assign(time_bnds=wam_input.time_bnds)
    wam_input = ensure_longitude_range(wam_input)
    # The tracking reads plain arrays, so it relies on this order. This takes almost no time
    wam_input = wam_input.transpose("time", "layer", *get_dims(wam_input), "bnds")

    for name, (units, _, _, description) in INPUT_VARIABLES.items():
        valid = (
            "at this time" if name == "s" else "average over the interval in time_bnds"
        )
        wam_input[name].attrs = {
            "units": units,
            "long_name": description,
            "cell_methods": "time: point" if name == "s" else "time: mean",
            "description": f"{description}, {valid}".capitalize(),
        }
    for name, units in [("latitude", "degrees_north"), ("longitude", "degrees_east")]:
        wam_input[name].attrs = {"units": units, "standard_name": name}
    wam_input.time.attrs = {"standard_name": "time", "bounds": "time_bnds"}
    wam_input = add_bounds(wam_input)

    wam_input.attrs = {
        "title": f"{title} preprocessed for use in WAM2layers",
        **credit,
        "references": f"{credit['references']}. {CITE_US}",
        "history": history,
        "Conventions": "CF-1.6",
    }
    if credit.get("license"):  # many licences ask to say that the data was changed
        wam_input.attrs["license"] += f". Changed by WAM2layers {__version__}"
    return wam_input


def log_balance(wam_input: xr.Dataset) -> None:
    """Log how much water appears and vanishes, without a cause in the input."""
    residual = wam_input.residual
    known = residual.notnull()  # not at the edges, or at the very first time
    if not known.any():
        return
    area = get_cell_sizes(wam_input)[0] * xr.ones_like(residual.isel(time=0, drop=True))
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
    if wam_input.fx.isel(time=0).isnull().all():  # only at the start of a dataset
        start = wam_input.time.dt.strftime("%Y-%m-%d %H:%M").values[0]
        logger.warning(f"{file}: you can't track through the intervals before {start}")
    file.parent.mkdir(exist_ok=True, parents=True)
    encoding = {name: {"zlib": True} for name in INPUT_VARIABLES}
    calendar = calendar or wam_input.time.dt.calendar
    encoding["time"] = {"units": "seconds since 1900-01-01", "calendar": calendar}
    wam_input.to_netcdf(file, encoding=encoding, unlimited_dims=["time"])
    logger.info(f"Wrote {file}")


def check_period(start, end, frequency, interval, calendar="standard"):
    """Stop if the end is before the start, and warn if the data has another interval.

    The frequency comes from older config files. We don't need it, because we know the interval.
    """
    if as_cftime(start, calendar) > as_cftime(end, calendar) and start[:10] != end:
        raise ValueError(f"The end ({end}) should be later than the start ({start})")
    if frequency is not None and pd.Timedelta(frequency) != interval:
        logger.warning(
            f"input_frequency is {frequency}, but this data has an interval of {interval}. We use "
            "that of the data. You can remove the setting"
        )


def run_in_parallel(script, *, parallel_preprocess, parallel_processes, **settings):
    """Call the function of a script for several days at once, with the same settings.

    Every day gets its own process, on the same computer. Each needs memory for a day of data,
    so don't use more processes than that fit. On a cluster, you can also start a script
    several times, each with its own period.
    """
    start, end = settings["preprocess_start_date"], settings["preprocess_end_date"]
    calendar = settings.get("calendar", "standard")
    days = xr.date_range(start[:10], end[:10], calendar=calendar, use_cftime=True)
    with Pool(parallel_processes) as pool:
        running = []
        for day in days.strftime("%Y-%m-%d"):
            settings["preprocess_start_date"] = max(start, day)
            settings["preprocess_end_date"] = min(end, f"{day}T23:59")
            running.append(pool.apply_async(script, kwds=dict(settings)))
        for result in running:
            result.get()  # wait until it's ready, and stop if there was an error
