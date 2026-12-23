"""The whole model again, in 100 lines of code: a second opinion that shares no code with the core.

For each step there is one table of moved water: so many kg went from this place to that place. Places
are numbers: the cells of the air, the ground under each column, OUTSIDE the domain, and NOWHERE: water
that appears in the weather data, or vanishes from it, without a reason. Water in a place is well mixed:

    share      = moved / all that leaves the same place     (without what vanishes: its tag stays)
    forward:   tagged kg in a place = sum over all that arrives:  share * tagged kg where it came from
    backward:  chance of a place    = sum over all that leaves:   share * chance where it goes

The chance is the part of the water in a place that becomes the rain that we ask about. That is all.
Arrays are [layer, latitude, longitude]: layer 0 at the ground, latitude evenly from north to south.
"""

import numpy as np

RADIUS = 6.371e6  # of the earth, in m


def table(before, after, east, south, rain, evaporation, mixing, around):
    """All that moves in one step, as three lists: from, to, kg. All input is in kg too.

    The wind blows through every side of the cells, so there is one more side than cells.
    """
    n, m, inner = before.size, rain.size, np.arange(len(before))[1:-1]
    air, ground = np.arange(n).reshape(before.shape), n + np.arange(m).reshape(rain.shape)
    outside, nowhere, moved = n + m, n + m + 1, []
    wide = np.pad(air, [(0, 0), (0, 0), (1, 1)], constant_values=outside)  # with the neighbours
    high = np.pad(air, [(0, 0), (1, 1), (0, 0)], constant_values=outside)
    if around:  # around the earth: the first side is also the last, so it counts once
        wide[..., -1], east = air[..., 0], np.where(np.arange(east.shape[-1]) == 0, 0, east)

    def move(a, b, kg):  # from a to b, or from b to a if kg is negative
        for start, end, x in (a, b, np.maximum(kg, 0)), (b, a, np.maximum(-kg, 0)):
            moved.append([np.broadcast_to(i, x.shape).ravel() for i in (start, end, x)])

    def rest():  # what each cell still has to give, and what it still has to get
        gone, come = (sum(np.bincount(x[i], x[2], n + m + 2) for x in moved) for i in (0, 1))
        return before - gone[:n].reshape(air.shape), after - come[:n].reshape(air.shape)

    # Rain leaves all layers, by the water that is there both before and after. Then the wind blows.
    there = np.minimum(before, after)
    move(air, ground, rain * there / there.sum(0))
    move(ground, air[0], evaporation)
    move(wide[..., :-1], wide[..., 1:], east)
    move(high[:, :-1], high[:, 1:], south)
    give, get = rest()
    if min(give.min(), get.min()) < 0:
        raise ValueError("The step is too long: more leaves or enters a cell than it holds")

    # Air sinks or rises to bring each layer what it lacks. What the whole column lacks has no
    # reason, and is divided over the layers. Then turbulence swaps equal amounts up and down.
    lack = get - give
    lack = lack - lack.sum(0) * (before + after) / (before + after).sum(0)
    free = np.minimum(give, get)
    free[inner] /= 2  # these have a neighbour on both sides
    above, below = free[1:], free[:-1]
    down = np.clip(np.cumsum(lack, 0)[:-1], -np.minimum(above, below), np.minimum(above, below))
    mixed = above * below / np.maximum(above + below, 1e-300)  # then both have the same tagged part
    swap = np.minimum(np.minimum(mixing * abs(down), mixed), np.minimum(above, below) - abs(down))
    for a, b, kg in (air[1:], air[:-1], down), (air[1:], air[:-1], swap), (air[:-1], air[1:], swap):
        move(a, b, kg)
    give, get = rest()
    move(air, air, np.minimum(give, get))  # this stays
    move(nowhere, air, np.maximum(get - give, 0))
    move(air, nowhere, np.maximum(give - get, 0))
    return [np.concatenate(x) for x in zip(*moved)]


def tables(forcing, i, mixing=3, longest_step=600):
    """The tables of all steps between the times i and i + 1."""
    lat, lon = (np.deg2rad(forcing[x].values.astype(float)) for x in ("latitude", "longitude"))
    dlat, dlon = lat[0] - lat[1], lon[1] - lon[0]
    sides = np.clip(np.append(lat + dlat / 2, lat[-1] - dlat / 2), -np.pi / 2, np.pi / 2)
    height, width = -np.diff(sides)[:, None] * RADIUS, np.cos(sides)[:, None] * RADIUS * dlon
    area = -np.diff(np.sin(sides))[:, None] * RADIUS**2 * dlon
    around = np.isclose(dlon * len(lon), 2 * np.pi)

    def at(time):  # water in kg, and kg/s through the sides: the mean of the cells next to it
        water, u, v = (forcing[x].values[time].astype(float) for x in ("water", "east", "north"))
        u = np.pad(u, [(0, 0), (0, 0), (1, 1)], mode="wrap" if around else "edge")
        v = np.pad(v, [(0, 0), (1, 1), (0, 0)], mode="edge")
        east, north = (u[..., 1:] + u[..., :-1]) / 2, (v[:, 1:] + v[:, :-1]) / 2
        return water * area, east * height, -north * width

    first, last = at(i), at(i + 1)
    rain, evaporation = (forcing[x].values[i + 1] * area for x in ("rain", "evaporation"))
    seconds = (forcing.time.values[i + 1] - forcing.time.values[i]) / np.timedelta64(1, "s")

    def step(j, parts):  # water changes during the step; the wind is that of the middle
        (w0, *_), (_, east, south), (w1, *_) = (
            [a + (b - a) * t / parts for a, b in zip(first, last)] for t in (j, j + 0.5, j + 1)
        )
        winds_and_ground = (kg * seconds / parts for kg in (east, south, rain, evaporation))
        return table(w0, w1, *winds_and_ground, mixing, around)

    for more in (1, 2, 4, 8, 16):  # shorter steps, until no cell gives more than it holds
        parts = int(np.ceil(seconds / longest_step)) * more
        try:
            return [step(j, parts) for j in range(parts)]
        except ValueError as error:
            why = error
    raise why


def follow(forcing, rain=None, evaporation=None, mixing=3, longest_step=600):
    """Follow a tag [time, latitude, longitude]: rain goes back in time, evaporation forward.

    Returns a map of the kg that it came from (or went to), and the total kg of each address.
    """
    back, (_, *shape) = rain is not None, forcing.rain.shape
    n, m, tag = (
        forcing.water[0].size,
        forcing.rain[0].size,
        np.asarray(rain if back else evaporation),
    )
    state, found, kg = np.zeros(n), np.zeros(m), dict(tagged=0, edge=0, unexplained=0)
    order = range(len(forcing.time) - 1)
    for i in reversed(order) if back else order:
        ground = tag[i + 1].ravel()
        for start, end, moved in tables(forcing, i, mixing, longest_step)[:: -1 if back else 1]:
            water = np.bincount(start, moved)[:n]
            vanishes = np.bincount(start, moved * (end == n + m + 1))[:n]
            leaves = np.maximum(water - vanishes, 1e-300)
            a, b = (end, start) if back else (start, end)  # the whole difference in direction
            share = np.concatenate([state if back else state / leaves, ground, [0, 0]])
            arrives = np.bincount(b, moved * share[a], n + m + 2)
            state = arrives[:n] / leaves if back else arrives[:n]
            found += arrives[n:-2]
            kg["tagged"] += np.bincount(a, moved, n + m + 2)[n:-2] @ ground
            kg["edge"] += arrives[-2]
            if back:
                kg["unexplained"] += arrives[-1] - vanishes @ state
    return found.reshape(shape), kg | {"in_air": (state * water).sum() if back else state.sum()}
