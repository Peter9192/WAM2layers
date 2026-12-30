"""Follow water through the atmosphere, forward or backward in time.

The function `track` goes through all steps. It takes and returns xarray datasets; see `io.py` to
read and write them. All water is in kg per grid cell, so the size of the cells and the length of
the timestep only matter at the start and end. Arrays are [layer, latitude, longitude]. The lower
layer comes first, and the first row is in the north.
"""

from collections.abc import Iterator
from datetime import UTC, datetime
from itertools import pairwise
from math import ceil
from typing import Literal

import numpy as np
import xarray as xr

from wam2layers import __version__
from wam2layers.reference.variables import DATA_ATTRIBUTES
from wam2layers.utils.calendar import CfDateTime, as_cftime
from wam2layers.utils.grid import add_bounds, get_cell_sizes, is_global

Direction = Literal["backward", "forward"]
# The water in each layer at the "start" and "end" of an interval or a timestep, and all that
# moves in between: "eastward", "northward", "downward", "rain" and "evaporation". In kg per cell
Interval = dict[str, np.ndarray]

# Output variables that are totals over a period. The tagged water in the air is at the end of it
TOTALS = [
    "e_track",
    "p_track_lower",
    "p_track_upper",
    "tagged_precip",
    "tagged_evap",
    "losses",
    "gains",
]


def get_interval(wam_input: xr.Dataset, i: int) -> Interval:
    """Return the water at the start and end of interval i, and all that moves in between."""
    start, end = wam_input.isel(time=i), wam_input.isel(time=i + 1)
    area, dy, dx = get_cell_sizes(wam_input)
    seconds = (end.time.item() - start.time.item()).total_seconds()
    return {
        "start": start.s.values * area,
        "end": end.s.values * area,
        "eastward": end.fx.values * dy * seconds,
        "northward": end.fy.values * dx * seconds,
        # Unknown at the edges, but there we remove the tag anyway
        "downward": np.nan_to_num(end.fz.values) * area * seconds,
        "rain": end.precip.values * area * seconds,
        "evaporation": end.evap.values * area * seconds,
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


def limit(step: Interval, mixing: float) -> Interval:
    """Return a step in which no more water moves than there is.

    At most half of the water in a cell moves to its neighbours. This is a safety margin: it
    leaves water for the vertical flux, that can empty the cell further, so that storages don't
    become negative. The exchange between the layers can at most empty the smallest one.
    """
    # TODO: make 1/2 configurable? And why is the limit for the exchange not 'just' the water in
    # the layer where it comes from?
    most = step["start"] / 2
    sideways = abs(step["eastward"]) + abs(step["northward"])
    factor = most / np.maximum(sideways, most)
    smallest = ((step["start"] + step["end"]) / 2).min(axis=0) / (1 + mixing)
    return step | {
        "wind_factor": factor,  # 1 if there was no need to limit the wind
        "eastward": step["eastward"] * factor,
        "northward": step["northward"] * factor,
        "downward": np.clip(step["downward"], -smallest, smallest),
    }


def to_layers(step: Interval) -> tuple[np.ndarray, np.ndarray]:
    """Return the rain out of both layers, and the evaporation into the lower one."""
    rain = step["rain"] * step["start"] / step["start"].sum(axis=0)
    evaporation = np.stack([step["evaporation"], 0 * step["evaporation"]])
    return rain, evaporation


def advect(
    fraction: np.ndarray,
    eastward: np.ndarray,
    northward: np.ndarray,
    periodic: bool = False,
) -> np.ndarray:
    """Return how the tag changes by the wind: water takes along the fraction where it was.

    Arguments:
        fraction: which part of the water is tagged, in both layers
        eastward, northward: water that moves in this timestep [kg], in both layers
        periodic: whether the first and last column are neighbours
    """
    # Between each cell and the one to the west. If periodic, the first follows the last
    flow = (np.roll(eastward, 1, axis=2) + eastward) / 2
    if not periodic:
        flow[:, :, 0] = 0
    moves = flow * np.where(flow > 0, np.roll(fraction, 1, axis=2), fraction)
    change = moves - np.roll(moves, -1, axis=2)

    # Between each row and the one to the south
    flow = (northward[:, :-1] + northward[:, 1:]) / 2
    moves = flow * np.where(flow > 0, fraction[:, 1:], fraction[:, :-1])
    change[:, :-1] += moves
    change[:, 1:] -= moves
    return change


def exchange(fraction: np.ndarray, downward: np.ndarray, mixing: float) -> np.ndarray:
    """Return how the tag changes by water that moves between the layers.

    Arguments:
        fraction: which part of the water is tagged, in both layers
        downward: net water that moves from the upper to the lower layer in this timestep [kg]
        mixing: extra exchange, as a factor of the net flux: the same amount goes up and down
    """
    lower, upper = fraction
    moves = downward * np.where(downward > 0, upper, lower)
    moves += mixing * abs(downward) * (upper - lower)
    return np.stack([moves, -moves])


def find_edge(shape: tuple[int, int], periodic: bool) -> np.ndarray:
    """Return True for the cells along the edge of the grid. We remove the tag there."""
    edge = np.ones(shape, dtype=bool)
    edge[1:-1, slice(None) if periodic else slice(1, -1)] = False
    return edge


def make_it_fit(
    tag: np.ndarray, water: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a tag that is not negative, and not more than all water, with what we changed.

    Arguments:
        tag: tagged water in both layers [kg]
        water: all water in both layers [kg]

    Returns:
        the new tag, and what was lost and gained in both layers together
    """
    # What doesn't fit in one layer goes to the other one
    too_much = np.maximum(tag - water, 0)
    tag = tag - too_much + too_much[::-1]
    fits = np.clip(tag, 0, water)
    lost = np.maximum(tag - fits, 0).sum(axis=0)
    gained = np.maximum(fits - tag, 0).sum(axis=0)
    return fits, lost, gained


def region_at(region: xr.DataArray, time: CfDateTime) -> np.ndarray:
    """Return the tagging region. If it moves, take the nearest time in the file."""
    if "time" in region.dims:
        region = region.sel(time=time, method="nearest")
    return region.values


def make_output(
    fields: dict[str, np.ndarray],
    grid: xr.Dataset,
    period: tuple[CfDateTime, CfDateTime],
    direction: Direction,
) -> xr.Dataset:
    """Return a dataset with the results, and a description of everything in it.

    Arguments:
        fields: a map for each variable. It needs a description in `DATA_ATTRIBUTES`
        grid: any data with the latitude and longitude
        period: where the tracking started and ended. Backward, the end is the earliest time
        direction: "backward" or "forward"
    """
    start, end = period
    dims = ["latitude", "longitude"]
    coords = {name: grid[name] for name in dims}
    ds = xr.Dataset({k: (dims, v) for k, v in fields.items()}, coords)
    for name in ds.data_vars:
        ds[name].attrs = DATA_ATTRIBUTES[name]
    ds.attrs = {
        "title": f"WAM2Layers {direction}tracking output file",
        "history": f"created on {datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} using wam2layers "
        f"version {__version__}; ",
        "source": "Moisture tracking applied to original data; UNKNOWN",
        "references": "doi.org/10.5281/zenodo.7010594, doi.org/10.5194/esd-5-471-2014",
        "Conventions": "CF-1.6",
    }
    ds = add_bounds(ds.expand_dims(time=[end]))
    return ds.assign(time_bnds=(["time", "bnds"], [[start, end]]))


def track(
    wam_input: xr.Dataset,
    region: xr.DataArray,
    tagging: tuple[str | CfDateTime, str | CfDateTime] | None = None,
    previous: xr.Dataset | None = None,
    direction: Direction = "backward",
    timestep: float = 600,
    mixing: float = 3,
    periodic: bool | None = None,
) -> xr.Dataset:
    """Tag the rain (backward) or evaporation (forward) of a region, and follow it.

    To track a long period, call this for one part after another, and pass the output of each part
    on to the next one. Backward, the last part comes first.

    Arguments:
        wam_input: water and transport in two layers, for the whole period. See `read_input`
        region: what to tag: 1 inside, and 0 outside. See `load_region`
        tagging: only tag between these two times, such as "2021-07-01". By default always
        previous: output to continue from. By default, there is no tagged water yet
        direction: "backward" tags rain, to find where it evaporated. "forward" tags
            evaporation, to find where it rains out
        timestep: in seconds. It becomes shorter if it doesn't fit in the interval of the input
        mixing: extra exchange between the layers, as a factor of the net vertical flux
        periodic: whether the first and last column are neighbours. By default, this follows
            from the longitudes

    Returns:
        what we tagged and found in this period, and the tagged water in the air at the end, in
        mm. That is the start of the period if we track backward
    """
    backward = direction == "backward"
    times = wam_input.indexes["time"]
    tag_from, tag_until = tagging or (times[0], times[-1])
    calendar = wam_input.time.dt.calendar
    tag_from, tag_until = as_cftime(tag_from, calendar), as_cftime(tag_until, calendar)
    if periodic is None:
        periodic = is_global(wam_input.longitude.values)
    edge = find_edge(wam_input.precip.shape[1:], periodic)

    area = get_cell_sizes(wam_input)[0]

    tag = np.zeros((2, *edge.shape))
    if previous is not None:
        layers = [previous.s_track_lower_restart, previous.s_track_upper_restart]
        tag = np.concatenate(layers) * area
    tagged_total, found_total = 0 * tag, 0 * tag
    losses, gains = 0 * tag[0], 0 * tag[0]
    wind_factor = np.ones(edge.shape)

    intervals = list(enumerate(pairwise(times)))
    for i, (time, end_time) in reversed(intervals) if backward else intervals:
        interval = get_interval(wam_input, i)
        if backward:
            interval = reverse(interval)
            time, end_time = end_time, time
        n_steps = ceil(abs(end_time - time).total_seconds() / timestep)
        length = (end_time - time) / n_steps  # negative if we track backward

        for step in split(interval, n_steps):
            is_tagged = tag_from <= time + length / 2 <= tag_until
            step = limit(step, mixing)
            rain, evaporation = to_layers(step)
            enters, leaves = (rain, evaporation) if backward else (evaporation, rain)

            # All that moves takes along the fraction that was tagged at the start
            # TODO: apply terms in successive steps instead of all at once?
            fraction = np.minimum(tag / step["start"], 1)
            tagged = is_tagged * region_at(region, time) * enters
            found = fraction * leaves
            tag = tag + tagged - found
            tag += advect(fraction, step["eastward"], step["northward"], periodic)
            tag += exchange(fraction, step["downward"], mixing)

            # TODO: treat water that appears or vanishes without a cause (in ERA5, or because
            # we limit the wind) the same in both directions. Now it gets no tag if it appears
            # in the direction of the tracking, and leaves its tag behind if it vanishes. But
            # what appears forward in time, vanishes backward. So forward, water that appears
            # gets no tag, while backward, its tag stays, as if the water had been there all
            # along. See "Forward and backward don't agree" in docs/exploration.md

            # What reaches the edge leaves the domain
            left = edge * tag.sum(axis=0)
            tag, lost, gained = make_it_fit(tag * ~edge, step["end"])

            tagged_total += tagged
            found_total += found
            losses += left + lost
            gains += gained
            wind_factor = np.minimum(wind_factor, step["wind_factor"].min(axis=0))
            time += length

    if backward:
        fields = {
            "e_track": found_total[0],  # all from the surface, so into the lower layer
            "tagged_precip": tagged_total.sum(axis=0),
        }
    else:
        fields = {
            "p_track_lower": found_total[0],
            "p_track_upper": found_total[1],
            "tagged_evap": tagged_total.sum(axis=0),
        }
    fields |= {
        "losses": losses,
        "gains": gains,
        "s_track_lower_restart": tag[0],
        "s_track_upper_restart": tag[1],
    }
    fields = {name: field / area for name, field in fields.items()}  # in mm
    fields["wind_factor"] = wind_factor
    period = (times[-1], times[0]) if backward else (times[0], times[-1])
    return make_output(fields, wam_input, period, direction)


def combine(outputs: list[xr.Dataset]) -> xr.Dataset:
    """Return one output for several periods that follow each other."""
    first, last = outputs[0], outputs[-1]
    combined = last.copy()  # with the tagged water in the air at the end
    combined["time_bnds"] = last.time_bnds.copy(
        data=[[first.time_bnds.values[0, 0], last.time_bnds.values[0, 1]]]
    )
    for name in last.data_vars:
        if name in TOTALS:
            total = sum(output[name].values for output in outputs)
            combined[name] = last[name].copy(data=total)
    if "wind_factor" in last:
        strongest = np.min([output.wind_factor.values for output in outputs], axis=0)
        combined["wind_factor"] = last.wind_factor.copy(data=strongest)
    return combined


def get_budget(
    output: xr.Dataset,
    previous: xr.Dataset | None = None,
    periodic: bool | None = None,
) -> dict[str, float]:
    """Return where the tagged water went, in % of all that was tagged.

    Water that was already in the air in the previous output counts as tagged, because we
    don't know how much that run has tagged in total.
    """
    area = get_cell_sizes(output)[0]
    if periodic is None:
        periodic = is_global(output.longitude.values)
    edge = find_edge(output.losses.shape[1:], periodic)

    def total(ds, *names):
        return sum((ds[name].values * area).sum() for name in names if name in ds)

    in_the_air = ["s_track_lower_restart", "s_track_upper_restart"]
    tagged = total(output, "tagged_precip", "tagged_evap")
    if previous is not None:
        tagged += total(previous, *in_the_air)
    left = (output.losses.values * area * edge).sum()
    amounts = {
        "found": total(output, "e_track", "p_track_lower", "p_track_upper"),
        "in the air": total(output, *in_the_air),
        "left the domain": left,
        "lost": total(output, "losses") - left,
        "gained": total(output, "gains"),
    }
    return {name: 100 * kg / tagged if tagged else 0 for name, kg in amounts.items()}
