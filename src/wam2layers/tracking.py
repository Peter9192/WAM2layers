"""Moisture tracking: follow rain back to its origin, or evaporation to where it rains out.

These functions are the steps of the calculation, from the input to one timestep. All water is
in kg per grid cell, so the size of the cells and the length of the timestep only matter when we
read the input. Arrays are [layer, latitude, longitude]. The lower layer comes first, the first
row is in the north, and the first column in the west.
"""

from collections.abc import Iterator
from typing import TypedDict

import numpy as np
import xarray as xr

from wam2layers.utils.grid import get_cell_sizes


class Interval(TypedDict):
    """The input of the tracking for one interval or timestep, in kg per grid cell.

    `get_interval` makes it from the variables of the input (between brackets), and `split` cuts
    it into timesteps. `start`, `end`, `eastward` and `northward` have two layers, the
    others are maps.
    """

    start: np.ndarray  # water in the atmosphere before (s)
    end: np.ndarray  # water in the atmosphere after (s)
    eastward: np.ndarray  # water that moves through the cell to the east (fx)
    northward: np.ndarray  # water that moves through the cell to the north (fy)
    downward: np.ndarray  # net water from the upper to the lower layer (fz)
    rain: np.ndarray  # at the surface (precip)
    evaporation: np.ndarray  # at the surface (evap)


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
        # Unknown at the edges, but there we remove the tracked water anyway
        "downward": np.nan_to_num(after.fz.values) * area * seconds,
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


def limit(step: Interval, mixing: float) -> Interval:
    """Return a step in which no more water moves than there is.

    At most half of the water in a cell moves to its neighbours. This is a safety margin: it leaves
    water for the exchange between the layers, that can empty the cell further. The exchange
    can at most empty the smallest layer.

    The step gets a "flux_factor": 1 if there was no need to limit the moisture flux.
    """
    # TODO: relax this limit. With shorter steps from `split`, as many as the strongest flux needs,
    # it may not be necessary at all. For now, it is the same as in earlier versions. And why is the limit for the exchange not 'just' the water in
    # the layer where it comes from?
    most = step["start"] / 2
    flux = abs(step["eastward"]) + abs(step["northward"])
    factor = most / np.maximum(flux, most)
    smallest = ((step["start"] + step["end"]) / 2).min(axis=0) / (1 + mixing)
    return step | {
        "flux_factor": factor,
        "eastward": step["eastward"] * factor,
        "northward": step["northward"] * factor,
        "downward": np.clip(step["downward"], -smallest, smallest),
    }


def divide_over_layers(step: Interval) -> tuple[np.ndarray, np.ndarray]:
    """Return the rain and evaporation of each layer, from those at the surface.

    Rain comes out of both layers, in proportion to how much water they have. Evaporation only
    goes into the lower layer.
    """
    rain = step["rain"] * step["start"] / step["start"].sum(axis=0)
    evaporation = np.stack([step["evaporation"], 0 * step["evaporation"]])
    return rain, evaporation


def advect(
    fraction: np.ndarray,
    eastward: np.ndarray,
    northward: np.ndarray,
    periodic: bool = False,
) -> np.ndarray:
    """Return how the tracked water changes by the wind: a tracked part of the water moves along.

    Arguments:
        fraction: which part of the water is tracked, in both layers
        eastward, northward: water that moves in this timestep [kg], in both layers
        periodic: whether the first and last column are neighbours
    """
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
    fraction: np.ndarray, downward: np.ndarray, mixing: float
) -> np.ndarray:
    """Return how the tracked water changes by water that moves between the layers.

    Arguments:
        fraction: which part of the water is tracked, in both layers
        downward: net water that moves from the upper to the lower layer in this timestep [kg]
        mixing: extra exchange, as a factor of the net exchange: as much goes up as down
    """
    lower, upper = fraction
    moves = downward * np.where(downward > 0, upper, lower)
    moves += mixing * abs(downward) * (upper - lower)
    return np.stack([moves, -moves])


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
        tracked: tracked water in both layers [kg]
        water: all water in both layers [kg]

    Returns:
        the new tracked water, and how much of it is lost and gained in both layers together
    """
    # What doesn't fit in one layer goes to the other one
    too_much = np.maximum(tracked - water, 0)
    tracked = tracked - too_much + too_much[::-1]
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
    mixing: float,
    periodic: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Follow the tracked water for one timestep. All water is in kg per grid cell.

    Arguments:
        tracked: tracked water in both layers of the atmosphere, at the start
        step: the input for this timestep, see `Interval`
        tag: which part of the rain or evaporation we tag: it is added to the tracked water
        backward: whether we go back in time and tag rain, or forward and tag evaporation
        mixing: extra exchange between the layers, as a factor of the net exchange
        periodic: whether the first and last column are neighbours

    Returns:
        the tracked water at the end, and maps of what was added and removed: "tagged",
        "found" (evaporated or rained out, in both layers), "left_domain", "lost" and "gained"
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
    tracked += redistribute(fraction, step["downward"], mixing)

    # TODO: treat water that appears or vanishes without a cause (in ERA5, or because we limit
    # the flux) the same in both directions. Now it gets no tag if it appears in the direction of
    # the tracking, and leaves its tag behind if it vanishes. But what appears forward in time,
    # vanishes backward. So forward, water that appears gets no tag, while backward, its tag
    # stays, as if the water had been there all along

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
