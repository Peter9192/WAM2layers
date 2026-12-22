"""WAM2layers: where does the rain come from, and where does evaporation go?

This file is the whole model. It follows a selected ("tagged") part of the atmospheric
moisture through a two-layer atmosphere, on a latitude/longitude grid:

- forward: tag evaporation in a region and see where it rains out;
- backward: tag precipitation in a region and see where it evaporated.

    forcing = xr.open_mfdataset("forcing/*.nc")
    for output in track(forcing, region, "backward", timestep=600):
        save(output, "output")

Every array of the atmosphere has the shape (layer, latitude, longitude), where layer 0 is
the upper and layer 1 the lower one. Rows go from north to south and columns from west to
east. Storages are in kg/m2 (the same as mm), and a timestep is in seconds.

The equations are explained in https://doi.org/10.5194/gmd-18-4335-2025
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

__version__ = "4.0.0.dev0"

FORCING = {
    "s_upper": "kg m-2, water in the upper layer",
    "s_lower": "kg m-2, water in the lower layer",
    "fx_upper": "kg m-1 s-1, eastward water flux in the upper layer",
    "fx_lower": "kg m-1 s-1, eastward water flux in the lower layer",
    "fy_upper": "kg m-1 s-1, northward water flux in the upper layer",
    "fy_lower": "kg m-1 s-1, northward water flux in the lower layer",
    "precip": "kg m-2 s-1, precipitation including dew, never negative",
    "evap": "kg m-2 s-1, evaporation, never negative",
}


# --- The experiment -------------------------------------------------------------------


def track(
    forcing,
    region,
    direction,
    timestep,
    tagging_period=(None, None),
    output_frequency="1D",
    kvf=3,
    restart=None,
):
    """Track moisture through all of the forcing, and yield the output of each period.

    Arguments:
        forcing: dataset with the variables in FORCING, on a regular grid with decreasing
            latitude. To track a shorter period or a smaller domain, pass a selection.
            If the longitudes go all the way around the earth, so does the moisture.
        region: data array with the part of each grid cell that is tagged, between 0 and 1.
            If it has a time dimension, the nearest time is used.
        direction: "forward" or "backward".
        timestep: in seconds. The forcing is interpolated to this time step.
        tagging_period: first and last time of tagging, for example
            ("2021-07-13", "2021-07-14T12:00"). A date without a time means the whole day.
        output_frequency: such as "1D" or "6h".
        kvf: strength of the turbulent exchange between the layers, relative to the net
            vertical flux.
        restart: output of an earlier run, which continues here.

    Yields:
        For every output period a dataset with the amounts of water in kg/m2 (mm).
    """
    if direction not in ("forward", "backward"):
        raise ValueError(f"direction is '{direction}', not 'forward' or 'backward'")
    forward = direction == "forward"

    dx, dy, area, edge = describe_grid(forcing)
    region = align(region, forcing)
    clock = make_clock(forcing, timestep)
    tagging = clock.isin(clock.sel(time=slice(*tagging_period))).values
    if not tagging.any():
        raise ValueError("the tagging period has no time steps in common with the forcing")
    is_output_time = (clock == clock.dt.floor(output_frequency)).values
    forcing_at = interpolator(forcing)

    s_track = np.zeros((2, *edge.shape), "float32")
    if restart is not None:
        s_track[0] = restart["s_track_upper_restart"].squeeze()
        s_track[1] = restart["s_track_lower_restart"].squeeze()

    totals = empty_totals(s_track)
    history = {"tagged": 0, "tracked": 0, "edges": 0, "lost": 0, "gained": 0}

    n_steps = len(clock) - 1
    for i in range(n_steps) if forward else reversed(range(n_steps)):
        s_first, *_ = forcing_at(i * timestep)
        _, fx, fy, precip, evap = forcing_at((i + 0.5) * timestep)
        s_last, *_ = forcing_at((i + 1) * timestep)
        s, s_next = (s_first, s_last) if forward else (s_last, s_first)
        now, end = (i, i + 1) if forward else (i + 1, i)

        # Water that moves from each cell to its eastern, southern and lower neighbour, in
        # kg/s (horizontal) and kg/m2/s (vertical)
        limit = stability_limit(fx * dy, fy * dx, s * area, timestep)
        to_east = to_next_cell(limit * fx * dy, axis=2)
        to_south = to_next_cell(-limit * fy * dx, axis=1)
        to_lower = vertical_flux(
            to_east, to_south, precip, evap, s_first, s_last, area, timestep, kvf
        )

        # Precipitation comes from both layers, evaporation goes to the lower layer
        precip = precip * s / s.sum(axis=0)
        evap = np.stack([np.zeros_like(evap), evap])

        # Backward tracking is forward tracking with the time reversed: the wind blows the
        # other way, rain adds water to the atmosphere, and evaporation removes it.
        if forward:
            source, sink = evap, precip
        else:
            source, sink = precip, evap
            to_east, to_south, to_lower = -to_east, -to_south, -to_lower

        # Tracked water goes along with the flow, in proportion to its share of the water
        share = np.minimum(s_track / s, 1)
        tagged = source * region_at(region, clock[now]) * tagging[now] * timestep
        tracked = sink * share * timestep
        transport = (
            convergence(upwind(to_east, share, axis=2), axis=2) / area
            + convergence(upwind(to_south, share, axis=1), axis=1) / area
            + exchange(to_lower, share, kvf)
        )
        s_track = s_track + transport * timestep + tagged - tracked
        s_track, edges, lost, gained = keep_in_bounds(s_track, s_next, edge)

        totals["tagged"] += tagged
        totals["tracked"] += tracked
        totals["edges"] += edges
        totals["lost"] += lost
        totals["gained"] += gained
        totals["limited"] += (limit < 1).mean()
        totals["steps"] += 1

        if is_output_time[end] or end in (0, n_steps):
            report(clock[end], totals, s_track, history, area)
            yield make_output(forcing, clock[end], direction, totals, s_track)
            totals = empty_totals(s_track)


# --- The physics ----------------------------------------------------------------------


def stability_limit(fx, fy, storage, timestep):
    """Factor that reduces the horizontal fluxes to half of the water in a cell.

    Water can't move further than one grid cell in one time step.
    """
    leaving = (np.abs(fx) + np.abs(fy)) * timestep
    with np.errstate(divide="ignore"):  # without wind there is no limit
        return np.minimum(1, 0.5 * storage / leaving)


def to_next_cell(flux, axis):
    """Flux through the face between each cell and the next, from the values in the cells.

    The last cell is followed by the first, as on a globe. That is harmless on a smaller
    domain, because there is never tracked water in the cells at its edge.
    """
    return (flux + np.roll(flux, -1, axis)) / 2


def convergence(flux, axis):
    """What comes in through one face of a cell minus what goes out through the other."""
    return np.roll(flux, 1, axis) - flux


def upwind(flux, share, axis):
    """Tracked part of a flux to the next cell: the share in the cell it comes from."""
    return flux * np.where(flux > 0, share, np.roll(share, -1, axis))


def exchange(to_lower, share, kvf):
    """Tracked water that both layers gain through the vertical flux and turbulence."""
    upper, lower = share
    net = to_lower * np.where(to_lower > 0, upper, lower)
    turbulent = kvf * np.abs(to_lower) * (upper - lower)
    return np.stack([-(net + turbulent), net + turbulent])


def vertical_flux(to_east, to_south, precip, evap, s_first, s_last, area, timestep, kvf):
    """Downward flux between the layers, which closes the moisture balance.

    The balance doesn't close completely, as the data is not perfect. The error that is
    left is divided over the layers in proportion to the water in them.
    """
    s_mean = (s_first + s_last) / 2
    surface = np.stack([np.zeros_like(evap), evap]) - precip * s_mean / s_mean.sum(axis=0)

    # TODO: `surface` is per m2 already, so it should not be divided by the area. As it is,
    # precipitation and evaporation hardly count here. Kept to get the same results as v3.
    # Correcting it gives 2% more tracked evaporation for the flood in the Eifel.
    inflow = (convergence(to_east, 2) + convergence(to_south, 1) + surface) / area
    missing = (s_last - s_first) - inflow * timestep
    error = missing.sum(axis=0) * s_last / s_last.sum(axis=0)
    to_lower = (missing - error)[1]

    # The gross flux, with turbulence, can't move more than the water in either layer
    maximum = s_mean.min(axis=0) / (kvf + 1)
    return np.clip(to_lower, -maximum, maximum) / timestep


def keep_in_bounds(s_track, s, edge):
    """Make sure that there is no more tracked water than water, and not less than zero."""
    # Water that reaches the edge leaves the domain
    edges = np.where(edge, s_track.sum(axis=0), 0)
    s_track = np.where(edge, 0, s_track)

    # What doesn't fit in one layer goes to the other
    excess = np.maximum(s_track - s, 0)
    s_track = s_track - excess + excess[::-1]

    gained = np.maximum(-s_track, 0).sum(axis=0)
    s_track = np.maximum(s_track, 0)

    # What still doesn't fit is lost
    lost = np.maximum(s_track - s, 0).sum(axis=0)
    return np.minimum(s_track, s), edges, lost, gained


# --- Grid, time and forcing -----------------------------------------------------------


def describe_grid(forcing):
    """Size of the grid cells in m and m2 for each latitude, and which cells are the edge."""
    # TODO: these are often in single precision, which makes the area up to 2e-5 too large or
    # too small. Kept to get the same results as v3; `.astype(float)` solves it.
    latitude = forcing["latitude"].values
    longitude = forcing["longitude"].values
    dlat = latitude[0] - latitude[1]
    dlon = longitude[1] - longitude[0]
    if dlat < 0 or dlon < 0:
        raise ValueError("latitude should decrease, and longitude should increase")

    degree = 111089.56  # length of 1 degree latitude [m]
    radius = 6.371e6  # of the earth [m]
    north = np.minimum(latitude + dlat / 2, 90) * np.pi / 180
    south = np.maximum(latitude - dlat / 2, -90) * np.pi / 180
    dy = dlat * degree
    dx = dlon * degree * (np.cos(north) + np.cos(south)) / 2
    area = np.pi / 180 * radius**2 * dlon * (np.sin(north) - np.sin(south))

    edge = np.ones((len(latitude), len(longitude)), bool)
    is_global = np.isclose(dlon * len(longitude), 360)
    edge[1:-1, slice(None) if is_global else slice(1, -1)] = False
    return dx[:, None], dy, area[:, None], edge


def align(region, forcing):
    """Region on the grid of the forcing, and zero where the region is not defined."""
    on_grid = region.reindex(
        latitude=forcing.latitude, longitude=forcing.longitude, method="nearest", tolerance=0.01
    ).fillna(0)
    if not on_grid.any():
        raise ValueError("the region has no cells in common with the forcing")
    return on_grid.transpose(..., "latitude", "longitude").load()


def region_at(region, time):
    if "time" in region.dims:
        region = region.sel(time=time, method="nearest")
    return region.values


def make_clock(forcing, timestep):
    """Begin and end times of all time steps, in the calendar of the forcing."""
    first, last = forcing.indexes["time"][[0, -1]]
    n_steps = (last - first).total_seconds() / timestep
    if n_steps % 1:
        raise ValueError(f"{first} to {last} is not a whole number of steps of {timestep} s")
    times = [first + pd.Timedelta(seconds=i * timestep) for i in range(int(n_steps) + 1)]
    return xr.DataArray(times, dims="time", coords={"time": times})


def interpolator(forcing):
    """Return a function that gives the forcing at a number of seconds after the start."""
    times = forcing.indexes["time"]
    seconds = (times - times[0]).total_seconds()
    forcing = forcing[list(FORCING)].transpose("time", "latitude", "longitude")

    @lru_cache(maxsize=3)
    def read(i):
        fields = forcing.isel(time=i).to_dataarray().values
        if np.isnan(fields).any():
            raise ValueError(f"the forcing at {times[i]} has missing values")
        return fields

    def forcing_at(second):
        after = np.searchsorted(seconds, second)
        fields = read(after)
        if seconds[after] != second:
            before = read(after - 1)
            weight = (second - seconds[after - 1]) / (seconds[after] - seconds[after - 1])
            fields = before + float(weight) * (fields - before)
        return fields[0:2], fields[2:4], fields[4:6], fields[6], fields[7]

    return forcing_at


# --- Output ---------------------------------------------------------------------------


def empty_totals(s_track):
    amounts = {name: np.zeros_like(s_track) for name in ("tagged", "tracked")}
    corrections = {name: np.zeros_like(s_track[0]) for name in ("edges", "lost", "gained")}
    return {**amounts, **corrections, "limited": 0, "steps": 0}


def make_output(forcing, time, direction, totals, s_track):
    """Dataset with the results of one output period."""
    if direction == "backward":
        results = {
            "e_track": (totals["tracked"][1], "evaporation that becomes tagged precipitation"),
            "tagged_precip": (totals["tagged"].sum(axis=0), "tagged precipitation"),
        }
    else:
        results = {
            "p_track_upper": (totals["tracked"][0], "tagged water that rains from the upper layer"),
            "p_track_lower": (totals["tracked"][1], "tagged water that rains from the lower layer"),
            "tagged_evap": (totals["tagged"][1], "tagged evaporation"),
        }
    results |= {
        "s_track_upper_restart": (s_track[0], "tracked water in the upper layer, at this time"),
        "s_track_lower_restart": (s_track[1], "tracked water in the lower layer, at this time"),
        "losses": (totals["edges"] + totals["lost"], "water that left the domain or didn't fit"),
        "gains": (totals["gained"], "water added to prevent negative amounts"),
    }
    dims = ("time", "latitude", "longitude")
    return xr.Dataset(
        {
            name: (dims, values[None].astype("float32"), {"long_name": text, "units": "kg m-2"})
            for name, (values, text) in results.items()
        },
        coords={
            "time": time.values[None],
            "latitude": forcing.latitude,
            "longitude": forcing.longitude,
        },
        attrs={
            "title": f"WAM2layers {direction} tracking, amounts per output period",
            "source": f"WAM2layers {__version__}, with: {forcing.attrs.get('source', 'unknown')}",
        },
    )


def save(output, folder):
    """Write one output period to a netCDF file that is named after its time."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    time = output["time"].dt.strftime("%Y-%m-%dT%H-%M").item()
    compressed = {name: {"zlib": True} for name in output.data_vars}
    output.to_netcdf(f"{folder}/tracked_{time}.nc", encoding=compressed)


def report(time, totals, s_track, history, area):
    """Print what happened to all water that was tagged so far."""
    for name in history:
        history[name] += (totals[name] * area).sum()
    in_air = (s_track * area).sum()
    percent = 100 / history["tagged"] if history["tagged"] else np.nan
    print(
        f"{time.dt.strftime('%Y-%m-%d %H:%M').item()}  of the tagged water,"
        f" {history['tracked'] * percent:.1f}% is tracked,"
        f" {in_air * percent:.1f}% is in the air,"
        f" {history['edges'] * percent:.1f}% left the domain,"
        f" {history['lost'] * percent:.1f}% is lost,"
        f" {history['gained'] * percent:.1f}% was added."
        f" Fluxes reduced in {100 * totals['limited'] / totals['steps']:.1f}% of the cells.",
        flush=True,
    )
