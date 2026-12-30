"""Moisture tracking in one script: where did the rain in the Rhine basin come from?

This is the whole model in its simplest form, for an example with the data of our tests. Run it
from the root of the repository:

    uv run src/wam2layers/tracking.py

All water is in kg per grid cell, so the size of the cells and the length of the timestep only
matter when we read the input. Arrays are [layer, latitude, longitude]. The lower layer comes
first, the first row is in the north, and the first column in the west.
"""

import numpy as np
import xarray as xr

from wam2layers.utils.grid import get_cell_sizes

N_STEPS = 6  # timesteps in each interval of the input
MIXING = 3  # extra exchange between the layers, as a factor of the net exchange


def get_interval(wam_input, i):
    """Return the water at the start and end of interval i, and all that moves in between [kg]."""
    before, after = wam_input.isel(time=i - 1), wam_input.isel(time=i)
    area, dy, dx = get_cell_sizes(wam_input)
    seconds = (after.time - before.time).dt.total_seconds().item()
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


def reverse(interval):
    """Return the same interval back in time: all water moves in the opposite direction."""
    return interval | {
        "start": interval["end"],
        "end": interval["start"],
        "eastward": -interval["eastward"],
        "northward": -interval["northward"],
        "downward": -interval["downward"],
    }


def split(interval, n_steps):
    """Go through equal steps: the water changes linearly, and all moves at a constant rate."""
    start, end = interval["start"], interval["end"]
    moves = {k: v / n_steps for k, v in interval.items() if k not in ["start", "end"]}
    for i in range(n_steps):
        yield {
            "start": start + i / n_steps * (end - start),
            "end": start + (i + 1) / n_steps * (end - start),
            **moves,
        }


def limit(step, mixing):
    """Return a step in which no more water moves than there is.

    At most half of the water in a cell moves with the wind. This is a safety margin: it leaves
    water for the exchange between the layers, that can empty the cell further. The exchange
    can at most empty the smallest layer.
    """
    most = step["start"] / 2
    wind = abs(step["eastward"]) + abs(step["northward"])
    factor = most / np.maximum(wind, most)
    smallest = ((step["start"] + step["end"]) / 2).min(axis=0) / (1 + mixing)
    return step | {
        "eastward": step["eastward"] * factor,
        "northward": step["northward"] * factor,
        "downward": np.clip(step["downward"], -smallest, smallest),
    }


def to_layers(step):
    """Return the rain out of both layers, and the evaporation into the lower one."""
    rain = step["rain"] * step["start"] / step["start"].sum(axis=0)
    evaporation = np.stack([step["evaporation"], 0 * step["evaporation"]])
    return rain, evaporation


def advect(fraction, eastward, northward):
    """Return how the tracked water changes by the wind: a tracked part of the water moves along.

    Arguments:
        fraction: which part of the water is tracked, in both layers
        eastward, northward: water that moves in this timestep [kg], in both layers
    """
    change = np.zeros(fraction.shape)

    # Between each cell and the one to the west
    flow = (eastward[:, :, :-1] + eastward[:, :, 1:]) / 2
    moves = flow * np.where(flow > 0, fraction[:, :, :-1], fraction[:, :, 1:])
    change[:, :, 1:] += moves
    change[:, :, :-1] -= moves

    # Between each cell and the one to the south
    flow = (northward[:, :-1] + northward[:, 1:]) / 2
    moves = flow * np.where(flow > 0, fraction[:, 1:], fraction[:, :-1])
    change[:, :-1] += moves
    change[:, 1:] -= moves
    return change


def exchange(fraction, downward, mixing):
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


def find_edge(shape):
    """Return True for the cells along the edge of the grid. There, water leaves the domain."""
    edge = np.ones(shape, dtype=bool)
    edge[1:-1, 1:-1] = False
    return edge


def make_it_fit(tracked, water):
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


def track_step(tracked, step, tag, mixing):
    """Follow the tracked water for one timestep. All water is in kg per grid cell.

    Arguments:
        tracked: tracked water in both layers of the atmosphere, at the start
        step: all water at the start and end, and all that moves in between
        tag: which part of the rain we tag: it is added to the tracked water
        mixing: extra exchange between the layers, as a factor of the net exchange

    Returns:
        the tracked water at the end, and maps of what was added and removed: "tagged",
        "found" (evaporated, in both layers), "left_domain", "lost" and "gained"
    """
    # Back in time, rain enters the atmosphere, and evaporation leaves it
    enters, leaves = to_layers(step)

    # All water that moves takes along the same fraction of tracked water
    fraction = np.minimum(tracked / step["start"], 1)
    tagged = tag * enters
    found = fraction * leaves
    tracked = tracked + tagged - found
    tracked += advect(fraction, step["eastward"], step["northward"])
    tracked += exchange(fraction, step["downward"], mixing)

    # What reaches the edge leaves the domain
    left = tracked * find_edge(tag.shape)
    tracked, lost, gained = make_it_fit(tracked - left, step["end"])
    return tracked, {
        "tagged": tagged.sum(axis=0),
        "found": found,
        "left_domain": left.sum(axis=0),
        "lost": lost,
        "gained": gained,
    }


wam_input = xr.open_dataset(
    "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
).transpose("time", "layer", "latitude", "longitude", ...)

# Which part of the rain we tag, in each grid cell
tag = xr.open_dataarray("tests/test_data/region_rhine.nc").values

area = get_cell_sizes(wam_input)[0]

# The water that we follow, in both layers. In the end it is all in one of the totals
tracked = np.zeros((2, *tag.shape))
totals = {}

# Go back in time: from the last interval of the input to the first one
for i in reversed(range(1, wam_input.time.size)):
    interval = reverse(get_interval(wam_input, i))
    for step in split(interval, N_STEPS):
        step = limit(step, MIXING)
        tracked, amounts = track_step(tracked, step, tag, MIXING)
        for name, water in amounts.items():
            totals[name] = totals.get(name, 0) + water

for name, water in {
    "evaporated in the domain": totals["found"].sum(),
    "came from outside the domain": totals["left_domain"].sum(),
    "was in the atmosphere at the start": tracked.sum(),
    "is lost, because it didn't fit": totals["lost"].sum(),
    "is gained, to prevent negative amounts": -totals["gained"].sum(),
}.items():
    print(f"{100 * water / totals['tagged'].sum():6.2f}% of the rain {name}")

dims = ["latitude", "longitude"]
output = xr.DataArray(
    totals["found"][0] / area, {name: wam_input[name] for name in dims}
)
output.attrs = {"units": "mm", "long_name": "evaporation that became tagged rain"}
output.to_netcdf("e_track.nc")
