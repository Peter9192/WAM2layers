"""Moisture tracking: follow rain back to its origin, or evaporation to where it rains out.

The function `track` does the tracking. All others are steps of the calculation, from the input
to one timestep. In these, all water is in kg per grid cell, so the size of the cells and the
length of the timestep only matter when we read the input. Arrays are [layer, latitude,
longitude]. The lower layer comes first, the first row is in the north, and the first column in
the west.
"""

from collections.abc import Iterator
from itertools import pairwise
from math import ceil
from typing import Literal, TypedDict

import numpy as np
import xarray as xr

from wam2layers import __version__
from wam2layers.provenance import CITE_US, CREDIT, describe_step, join_history
from wam2layers.utils.calendar import CfDateTime, as_cftime
from wam2layers.utils.grid import get_cell_sizes, get_dims, is_global


class Interval(TypedDict):
    """The input of the tracking for one interval or timestep, in kg per grid cell.

    `get_interval` makes it from the variables of the input (between brackets), and `split` cuts
    it into timesteps. `start`, `end`, `eastward` and `northward` have a map for each layer, and
    `downward` has one for each boundary between two layers. The others are maps.
    """

    start: np.ndarray  # water in the atmosphere before (s)
    end: np.ndarray  # water in the atmosphere after (s)
    eastward: np.ndarray  # water that moves through the cell to the east (fx)
    northward: np.ndarray  # water that moves through the cell to the north (fy)
    downward: np.ndarray  # net water through each boundary between layers (fz)
    rain: np.ndarray  # at the surface (precip)
    evaporation: np.ndarray  # at the surface (evap)


# What `track` returns. All in mm, for each grid cell
OUTPUT = {
    "tagged": "rain (backward) or evaporation (forward) that we tagged",
    "found": "evaporation that became tagged rain, or rain from tagged evaporation",
    "left_domain": "tracked water that reached the edge, where we stop following it",
    "lost": "tracked water that was removed, because there was more than all water",
    "gained": "tracked water that was added, to prevent negative amounts",
    "in_atmosphere": "tracked water that is still in the atmosphere where the tracking ends",
}


def create_tags(
    region: xr.DataArray,
    wam_input: xr.Dataset,
    start: str | CfDateTime,
    end: str | CfDateTime,
) -> xr.DataArray:
    """Return which part of the rain or evaporation to tag: that in a region, in some period.

    Arguments:
        region: 1 inside the region, and 0 outside, in each grid cell. If it moves, it also has
            a time dimension. For each interval, we use the time nearest to the middle of it
        wam_input: input of the tracking. The tags get the same times
        start, end: only tag in this period, such as "2021-07-01" or "2021-07-01T12:00"

    Returns:
        a number from 0 to 1 for each grid cell and time. As for the rain itself, each value is for
        the interval that ends at that time. If the period starts or ends halfway an interval, we
        tag half of the water, because we don't know when it rained within the interval
    """
    calendar = wam_input.time.dt.calendar
    start, end = as_cftime(start, calendar), as_cftime(end, calendar)
    if start > end:
        raise ValueError(f"The tagging ends ({end}) before it starts ({start})")
    times = wam_input.time.convert_calendar(calendar, use_cftime=True).indexes["time"]
    parts, middles = [0.0], [times[0]]  # no interval ends at the first time
    for before, after in pairwise(times):
        overlap = min(after, end) - max(before, start)
        parts.append(max(overlap / (after - before), 0))
        middles.append(before + (after - before) / 2)
    if "time" in region.dims:
        region = region.convert_calendar(calendar, use_cftime=True)
        region = region.sel(time=middles, method="nearest")
        region = region.assign_coords(time=wam_input.time)
    tags = region * xr.DataArray(parts, {"time": wam_input.time}, ["time"])
    step = describe_step("create_tags", start=start, end=end)
    return tags.assign_attrs(history=join_history(region.attrs.get("history"), step))


def track(
    wam_input: xr.Dataset,
    rain: xr.DataArray | None = None,
    evaporation: xr.DataArray | None = None,
    previous: xr.Dataset | None = None,
    timestep: float = 600,
    mixing_factor: float = 3,
    periodic: bool | None = None,
) -> xr.Dataset:
    """Follow tagged rain back to where it evaporated, or evaporation to where it rains out.

    What you tag decides the direction: rain goes back in time, and evaporation goes forward.

    To track a long period, call this for one part after another, and pass the output of each
    part on to the next one. Backward, the last part comes first.

    Arguments:
        wam_input: dataset with water and transport in two layers, for the whole period
        rain, evaporation: tag one of these. Which part of it, from 0 to 1, in each grid cell.
            If it has a time dimension, it should have the same times as the input. As for the
            rain itself, each value is for the interval that ends at that time. See `create_tags`
        previous: output to continue from. By default, there is no tracked water yet
        timestep: in seconds. It becomes shorter if it doesn't fit in the interval of the input
        mixing_factor: extra exchange between the layers, as a factor of the net exchange. It never does
            more than mix them completely
        periodic: whether the first and last column are neighbours. By default, this follows
            from the longitudes: if they go all around the world

    Returns:
        dataset with the variables in `OUTPUT`. All tagged water is somewhere:
        tagged + gained = found + left_domain + lost + in_atmosphere (with that of the previous
        output on the left side). If flux_factor is below 1, the timestep is too long: more
        than half of the water in a cell would move away, so there we limited the moisture flux.
        The attributes tell how it was made, and whom to give credit, see `provenance.py`
    """
    if (rain is None) == (evaporation is None):
        raise ValueError("Tag either rain (goes back) or evaporation (goes forward)")
    backward = rain is not None
    tags = rain if backward else evaporation

    # Stop if they have different grids or times
    xr.align(wam_input, tags, join="exact")
    maps = get_dims(wam_input)
    # New preprocessed files already have this order, but older files and other data may not
    wam_input = wam_input.transpose("time", "layer", *maps, ...)
    tags = tags.transpose(..., *maps).astype(float)
    times = wam_input.indexes["time"]
    if periodic is None:
        periodic = is_global(wam_input.longitude.values)

    # The water that we follow, in each layer. In the end it is all in one of the totals
    tracked = np.zeros(wam_input.s.shape[1:])
    if previous is not None:
        tracked = previous.in_atmosphere.values * get_cell_sizes(wam_input)[0]
    totals = {}
    flux_factor = np.ones(tracked.shape[1:])

    intervals = range(1, len(times))
    for i in reversed(intervals) if backward else intervals:
        interval = get_interval(wam_input, i)
        if backward:
            interval = reverse(interval)
        tag = tags.isel(time=i).values if "time" in tags.dims else tags.values

        n_steps = ceil((times[i] - times[i - 1]).total_seconds() / timestep)
        for step in split(interval, n_steps):
            step = limit(step, mixing_factor)
            tracked, amounts = track_step(tracked, step, tag, backward, periodic)
            for name, water in amounts.items():
                totals[name] = totals.get(name, 0) + water
            flux_factor = np.minimum(flux_factor, step["flux_factor"].min(axis=0))

    totals["in_atmosphere"] = tracked
    output = make_output(totals, wam_input, "backward" if backward else "forward")
    description = (
        "part of the moisture flux that we used, where the timestep is too long for it"
    )
    about = {"units": "1", "description": description}
    output["flux_factor"] = (maps, flux_factor, about)
    # So that you can always find out where this output comes from
    settings = {
        "timestep": timestep,
        "mixing_factor": mixing_factor,
        "periodic": str(periodic),  # a netCDF file can't have True or False
    }
    history = join_history(
        wam_input.attrs.get("history"),
        tags.attrs.get("history"),
        describe_step("track", **settings),
    )
    credit = {name: wam_input.attrs.get(name) for name in CREDIT}
    credit = {name: text for name, text in credit.items() if text}
    return output.assign_attrs(
        credit,
        references=credit.get("references", CITE_US),
        history=history,
        version=__version__,
        input=wam_input.attrs.get("source", "unknown"),
        **settings,
    )


def combine(outputs: list[xr.Dataset]) -> xr.Dataset:
    """Return one output for several periods, in the order in which we tracked them.

    Its start and end are those of all periods together. The history is that of the last one.
    """
    combined = outputs[-1].copy()  # it has the water that is still in the atmosphere
    for name in ["tagged", "found", "left_domain", "lost", "gained"]:
        total = sum(output[name].values for output in outputs)
        combined[name] = combined[name].copy(data=total)
    lowest = np.min([ds.flux_factor.values for ds in outputs], axis=0)
    combined["flux_factor"] = combined.flux_factor.copy(data=lowest)
    return combined.assign_coords(
        start=min(output.start.values[()] for output in outputs),
        end=max(output.end.values[()] for output in outputs),
    )


def get_budget(
    output: xr.Dataset, previous: xr.Dataset | None = None
) -> dict[str, float]:
    """Return where the tagged water went, in % of all tagged water.

    Water that was already in the atmosphere in the previous output also counts as tagged.
    """
    area = get_cell_sizes(output)[0]
    kg = (output * area).sum()
    tagged = kg.tagged.item()
    if previous is not None:
        tagged += (previous.in_atmosphere.values * area).sum()
    names = ["found", "left_domain", "in_atmosphere", "lost", "gained"]
    return {n: 100 * kg[n].item() / tagged if tagged else 0.0 for n in names}


def make_output(
    totals: dict[str, np.ndarray],
    wam_input: xr.Dataset,
    direction: Literal["backward", "forward"],
) -> xr.Dataset:
    """Return a dataset with the totals in mm, from maps in kg per grid cell."""
    area = get_cell_sizes(wam_input)[0]
    maps = get_dims(wam_input)
    times, calendar = wam_input.indexes["time"], wam_input.time.dt.calendar
    output = xr.Dataset(
        coords={
            "layer": ["lower", "upper"],
            **{name: wam_input[name] for name in ["latitude", "longitude"]},
            "start": as_cftime(times[0], calendar),
            "end": as_cftime(times[-1], calendar),
        },
        attrs={"direction": direction},
    )
    for name, description in OUTPUT.items():
        dims = ["layer", *maps] if totals[name].ndim == 3 else maps
        about = {"units": "mm", "description": description}
        output[name] = (dims, totals[name] / area, about)
    return output


def get_interval(wam_input: xr.Dataset, i: int) -> Interval:
    """Return the water before and after interval i, and all that moves in between [kg]."""
    before, after = wam_input.isel(time=i - 1), wam_input.isel(time=i)
    times = wam_input.indexes["time"]
    area, dy, dx = get_cell_sizes(wam_input)
    seconds = (times[i] - times[i - 1]).total_seconds()
    return {
        "start": before.s.values * area,
        "end": after.s.values * area,
        "eastward": after.fx.values * dy * seconds,
        "northward": after.fy.values * dx * seconds,
        # With two layers, there is one boundary. The flux through it is unknown at the edges,
        # but there we remove the tracked water anyway
        "downward": np.nan_to_num(after.fz.values[None]) * area * seconds,
        "rain": after.precip.values * area * seconds,
        "evaporation": after.evap.values * area * seconds,
    }


def reverse(interval: Interval) -> Interval:
    """Return the same interval back in time: all water moves in the opposite direction."""
    return interval | {
        "start": interval["end"],
        "end": interval["start"],
        "eastward": -interval["eastward"],
        "northward": -interval["northward"],
        "downward": -interval["downward"],
    }


def split(interval: Interval, n_steps: int) -> Iterator[Interval]:
    """Go through equal steps: the water changes linearly, and all moves at a constant rate."""
    start, end = interval["start"], interval["end"]
    moves = {k: v / n_steps for k, v in interval.items() if k not in ["start", "end"]}
    for i in range(n_steps):
        yield {
            "start": start + i / n_steps * (end - start),
            "end": start + (i + 1) / n_steps * (end - start),
            **moves,
        }


def limit(step: Interval, mixing_factor: float) -> Interval:
    """Return a step in which no more water moves than there is.

    At most half of the water in a cell moves to its neighbours. This is a safety margin: it leaves
    water for the exchange between the layers, that can empty the cell further. The net exchange
    can at most empty the smallest of the two layers next to a boundary.

    The step gets two new items:
        flux_factor: 1 if there was no need to limit the moisture flux
        mixed: water that goes up and also down through each boundary, apart from the net exchange.
            This is `mixing_factor` times the net exchange, but never more than mixes the layers completely
    """
    # TODO: relax this limit. With shorter steps from `split`, as many as the strongest flux needs,
    # it may not be necessary at all. For now, it is the same as in earlier versions. And why is the
    # limit for the exchange not 'just' the water in the layer where it comes from?
    most = step["start"] / 2
    flux = abs(step["eastward"]) + abs(step["northward"])
    factor = most / np.maximum(flux, most)
    water = (step["start"] + step["end"]) / 2
    water[1:-1] /= 2  # layers in the middle lose water through two boundaries
    smallest = np.minimum(water[:-1], water[1:])
    downward = np.clip(step["downward"], -smallest, smallest)

    # Two layers with a and b of water are completely mixed if a * b / (a + b) goes up and also
    # down: then the tracked part is the same in both. With more, they would start to swap places.
    # The net exchange mixes too, so first take away what leaves each layer in that way
    water = step["start"].copy()
    water[1:-1] /= 2
    lower = np.maximum(water[:-1] + np.minimum(downward, 0), 0)
    upper = np.maximum(water[1:] - np.maximum(downward, 0), 0)
    completely = lower * upper / (water[:-1] + water[1:])
    return step | {
        "flux_factor": factor,
        "eastward": step["eastward"] * factor,
        "northward": step["northward"] * factor,
        "downward": downward,
        "mixed": np.minimum(mixing_factor * abs(downward), completely),
    }


def divide_over_layers(step: Interval) -> tuple[np.ndarray, np.ndarray]:
    """Return the rain and evaporation of each layer, from those at the surface.

    Rain comes out of all layers, in proportion to how much water they have. Evaporation only
    goes into the lowest layer.
    """
    rain = step["rain"] * step["start"] / step["start"].sum(axis=0)
    evaporation = np.zeros_like(rain)
    evaporation[0] = step["evaporation"]
    return rain, evaporation


def advect(
    fraction: np.ndarray,
    eastward: np.ndarray,
    northward: np.ndarray,
    periodic: bool = False,
) -> np.ndarray:
    """Return how the tracked water changes by the wind: a tracked part of the water moves along.

    Arguments:
        fraction: which part of the water is tracked, in each layer
        eastward, northward: water that moves in this timestep [kg], in each layer
        periodic: whether the first and last column are neighbours
    """
    # The flow through a side is the average of the cells next to it. We also tried to take this
    # average for each level, before adding them up to layers. That changed the results by 0.1%,
    # and the input would need more storage

    # Between each cell and the one to the west. If periodic, the first follows the last
    flow = (np.roll(eastward, 1, axis=2) + eastward) / 2
    if not periodic:
        flow[:, :, 0] = 0
    moves = flow * np.where(flow > 0, np.roll(fraction, 1, axis=2), fraction)
    change = moves - np.roll(moves, -1, axis=2)

    # Between each cell and the one to the south
    flow = (northward[:, :-1] + northward[:, 1:]) / 2
    moves = flow * np.where(flow > 0, fraction[:, 1:], fraction[:, :-1])
    change[:, :-1] += moves
    change[:, 1:] -= moves
    return change


def redistribute(
    fraction: np.ndarray, downward: np.ndarray, mixed: np.ndarray
) -> np.ndarray:
    """Return how the tracked water changes by water that moves between the layers.

    Arguments:
        fraction: which part of the water is tracked, in each layer
        downward: net water that moves through each boundary in this timestep [kg]
        mixed: water that goes up and also down through each boundary, apart from that [kg]
    """
    # Between each layer and the one above it
    lower, upper = fraction[:-1], fraction[1:]
    moves = downward * np.where(downward > 0, upper, lower)
    moves += mixed * (upper - lower)
    change = np.zeros_like(fraction)
    change[:-1] += moves
    change[1:] -= moves
    return change


def find_edge(shape: tuple[int, int], periodic: bool = False) -> np.ndarray:
    """Return True for the cells along the edge of the grid. There, water leaves the domain.

    If the grid is periodic, there is no edge in the west and east.
    """
    edge = np.ones(shape, dtype=bool)
    edge[1:-1, slice(None) if periodic else slice(1, -1)] = False
    return edge


def make_it_fit(
    tracked: np.ndarray, water: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return tracked water that is not negative, and not more than all water.

    Arguments:
        tracked: tracked water in each layer [kg]
        water: all water in each layer [kg]

    Returns:
        the new tracked water, and how much of it is lost and gained in all layers together
    """
    # What doesn't fit in one layer goes to the one below, or from the lowest to the one above
    too_much = np.maximum(tracked - water, 0)
    tracked = tracked - too_much
    tracked[:-1] += too_much[1:]
    tracked[1] += too_much[0]
    # What still doesn't fit is lost
    fits = np.clip(tracked, 0, water)
    lost = np.maximum(tracked - fits, 0).sum(axis=0)
    gained = np.maximum(fits - tracked, 0).sum(axis=0)
    return fits, lost, gained


def track_step(
    tracked: np.ndarray,
    step: Interval,
    tag: np.ndarray,
    backward: bool,
    periodic: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Follow the tracked water for one timestep. All water is in kg per grid cell.

    Arguments:
        tracked: tracked water in each layer of the atmosphere, at the start
        step: the input for this timestep, from `limit`
        tag: which part of the rain or evaporation we tag: it is added to the tracked water
        backward: whether we go back in time and tag rain, or forward and tag evaporation
        periodic: whether the first and last column are neighbours

    Returns:
        the tracked water at the end, and maps of what was added and removed: "tagged",
        "found" (evaporated or rained out, in each layer), "left_domain", "lost" and "gained"
    """
    # Back in time, rain enters the atmosphere, and evaporation leaves it
    rain, evaporation = divide_over_layers(step)
    enters, leaves = (rain, evaporation) if backward else (evaporation, rain)

    # All water that moves takes along the same fraction of tracked water
    # TODO: apply terms in successive steps instead of all at once?
    fraction = np.minimum(tracked / step["start"], 1)
    tagged = tag * enters
    found = fraction * leaves
    tracked = tracked + tagged - found
    tracked += advect(fraction, step["eastward"], step["northward"], periodic)
    tracked += redistribute(fraction, step["downward"], step["mixed"])

    # TODO: treat water that appears or vanishes without a cause (in ERA5, or because we limit
    # the flux) the same in both directions. Now it gets no tag if it appears in the direction of
    # the tracking, and leaves its tag behind if it vanishes. But what appears forward in time,
    # vanishes backward. So forward, water that appears gets no tag, while backward, its tag
    # stays, as if the water had been there all along.

    # What reaches the edge leaves the domain
    left = tracked * find_edge(tag.shape, periodic)
    tracked, lost, gained = make_it_fit(tracked - left, step["end"])
    return tracked, {
        "tagged": tagged.sum(axis=0),
        "found": found,
        "left_domain": left.sum(axis=0),
        "lost": lost,
        "gained": gained,
    }
