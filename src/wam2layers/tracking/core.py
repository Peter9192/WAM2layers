"""The numerics of the tracking.

All water is in kg per grid cell. So the size of the cells and the length of the timestep
only matter when we read and write. Everything here works on plain numpy arrays, and returns
new arrays without changing its input. Arrays with both layers have shape [layer, latitude,
longitude]; the lower layer comes first, and the first row is in the north.

An interval is a dictionary with a start and an end, and all that moves in between. A timestep
is a shorter interval, so it looks the same:

    time_start, time_end        the start and end, in the direction of the tracking
    water_start, water_end      all water in both layers at those times
    eastward, northward         water that moves with the wind, in both layers
    downward                    water that moves from the upper to the lower layer, net
    rain, evaporation           water that leaves to and comes from the surface, no layers
"""

import numpy as np


def reverse(interval):
    """Return the same interval back in time: all water moves in the opposite direction.

    Rain and evaporation stay positive: the time loop lets rain enter and evaporation leave.
    """
    return interval | {
        "time_start": interval["time_end"],
        "time_end": interval["time_start"],
        "water_start": interval["water_end"],
        "water_end": interval["water_start"],
        "eastward": -interval["eastward"],
        "northward": -interval["northward"],
        "downward": -interval["downward"],
    }


def split(interval, n_steps):
    """Go through equal timesteps, one by one.

    The amount of water changes linearly. All that moves does so at a constant rate, because
    we only know the average over the interval.
    """
    names = ["eastward", "northward", "downward", "rain", "evaporation"]
    moves = {name: interval[name] / n_steps for name in names}

    def at(i, name):
        start, end = interval[f"{name}_start"], interval[f"{name}_end"]
        return start + i * (end - start) / n_steps

    for i in range(n_steps):
        yield {
            "time_start": at(i, "time"),
            "time_end": at(i + 1, "time"),
            "water_start": at(i, "water"),
            "water_end": at(i + 1, "water"),
            **moves,
        }


def limit_wind(step):
    """Return a step in which at most half of the water in a cell moves with the wind.

    This is a safety margin. It leaves water for the vertical flux, that can empty the cell
    further, so that storages don't become negative.

    Also return the factor by which the wind is reduced: 1 if there was no need to limit it.
    """
    # TODO: make 1/2 configurable?
    most = step["water_start"] / 2
    factor = most / np.maximum(abs(step["eastward"]) + abs(step["northward"]), most)
    limited = {name: step[name] * factor for name in ["eastward", "northward"]}
    return step | limited, factor


def limit_exchange(step, mixing):
    """Return a step in which the vertical flux can at most empty the smallest layer.

    That is the gross flux, with the mixing: mixing + 1 times the net flux.
    """
    # TODO why is this not 'just' the upstream bucket?
    smallest = ((step["water_start"] + step["water_end"]) / 2).min(axis=0)
    most = smallest / (mixing + 1)
    return step | {"downward": np.clip(step["downward"], -most, most)}


def to_layers(step):
    """Return the rain out of both layers, and the evaporation into the lower one."""
    water = step["water_start"]
    rain = step["rain"] * water / water.sum(axis=0)
    evaporation = np.stack([step["evaporation"], 0 * step["evaporation"]])
    return rain, evaporation


def advect(fraction, eastward, northward, periodic=False):
    """Return how much the tag in each cell changes by the wind.

    This is the donor cell (or upwind) scheme: water that moves to the next cell takes along
    the tag of the cell where it comes from. Nothing moves through the edges of the grid.

    Arguments:
        fraction: which part of the water is tagged
        eastward, northward: water that moves in each cell. What goes through the side
            between two cells is the average of those cells
        periodic: whether the first and last column are neighbours

    Example:
        All water in the middle is tagged. Of every cell, half moves to the east and a
        quarter to the north:

        >>> fraction = np.zeros((1, 5, 5))
        >>> fraction[0, 2, 2] = 1
        >>> wind = np.ones((1, 5, 5))
        >>> advect(fraction, 0.5 * wind, 0.25 * wind)[0, 1:-1, 1:-1]
        array([[ 0.  ,  0.25,  0.  ],
               [ 0.  , -0.75,  0.5 ],
               [ 0.  ,  0.  ,  0.  ]])
    """
    # Between each cell and the one to the west. The first column follows after the last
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


def exchange(fraction, downward, mixing):
    """Return how much the tag in each layer changes by water that moves between them.

    The net flux takes along the tag of the layer where it comes from. On top of that, there
    is extra mixing by convection: `mixing` times as much goes both up and down.
    """
    lower, upper = fraction
    moves = downward * np.where(downward > 0, upper, lower)
    moves += mixing * abs(downward) * (upper - lower)
    return np.stack([moves, -moves])


def make_it_fit(tag, water):
    """Return a tag between 0 and all water in each layer, and what is lost and gained.

    What doesn't fit in one layer goes to the other one. If it doesn't fit there either, it is
    lost. Negative amounts become 0, so then we gain some tag.
    """
    too_much = np.maximum(tag - water, 0)
    tag = tag - too_much + too_much[::-1]
    fits = np.clip(tag, 0, water)
    return fits, np.maximum(tag - fits, 0), np.maximum(fits - tag, 0)
