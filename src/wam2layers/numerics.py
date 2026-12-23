"""One time step of the model, in plain numpy.

Arrays are [latitude, longitude] with latitude decreasing. Fields are dicts:

    states: upper, lower                       total moisture (kg m-2)
    fluxes: fx_upper, fy_upper, fx_lower, fy_lower   through the cell (kg s-1),
            precip, evap                       (kg m-2 s-1)

The equations are those of version 3 (https://doi.org/10.5194/gmd-18-4335-2025).
"""

from dataclasses import dataclass

import numpy as np

LAYERS = ("upper", "lower")


@dataclass
class Grid:
    area: np.ndarray  # m2, [latitude, 1]
    periodic: bool  # does the last longitude touch the first one?

    def edge(self, shape):
        """True in the outermost cells, where water leaves the domain."""
        edge = np.ones(shape, dtype=bool)
        edge[1:-1, slice(None) if self.periodic else slice(1, -1)] = False
        return edge


def limit_fluxes(fluxes, state, grid, dt):
    """Make sure that not more water leaves a cell than there is.

    At most half of the water may go through a cell in one step, shared between x and y.
    Returns the limited fluxes, and in which part of the grid the limit was needed.
    """
    limited, n = dict(fluxes), 0
    for layer in LAYERS:
        fx, fy = fluxes["fx_" + layer], fluxes["fy_" + layer]
        total = np.abs(fx) + np.abs(fy)
        room = 0.5 * state[layer] * grid.area / dt
        # Without wind there is nothing to limit (and nothing to divide by)
        factor = np.where(total > room, room / np.where(total > 0, total, 1), 1)
        limited["fx_" + layer] = fx * factor
        limited["fy_" + layer] = fy * factor
        n += np.mean(factor < 0.999)
    return limited, n / 2


def divergence(fx, fy, periodic):
    """Net outflow in kg s-1. Latitude decreases, hence the minus sign for y."""
    if periodic:
        dfx = (np.roll(fx, -1, axis=1) - np.roll(fx, 1, axis=1)) / 2
    else:
        dfx = np.gradient(fx, axis=1)
    return dfx - np.gradient(fy, axis=0)


def vertical_flux(fluxes, state0, state1, grid, dt, kvf, like_v3=False):
    """Flux between the layers in kg m-2 s-1, positive downward: what closes the balance.

    What still doesn't fit is shared between the layers, in proportion to their water. The
    flux, including the extra mixing (kvf), may not empty the smallest of the two layers.

    Version 3 divided precipitation and evaporation by the area of the cell, although they
    are per m2 already, so they hardly counted. It also treated the first and last longitude
    as edges on a global grid.
    """
    mean = {layer: (state0[layer] + state1[layer]) / 2 for layer in LAYERS}
    column = mean["upper"] + mean["lower"]
    per_m2 = grid.area if like_v3 else 1
    periodic = grid.periodic and not like_v3

    residual = {}
    for layer in LAYERS:
        surface = fluxes["precip"] * mean[layer] / column
        if layer == "lower":
            surface = surface - fluxes["evap"]
        outflow = divergence(fluxes["fx_" + layer], fluxes["fy_" + layer], periodic)
        residual[layer] = (
            state1[layer] - state0[layer] + dt * (outflow / grid.area + surface / per_m2)
        )

    share = state1["lower"] / (state1["lower"] + state1["upper"])
    flux = residual["lower"] - share * (residual["upper"] + residual["lower"])
    limit = np.minimum(mean["upper"], mean["lower"]) / (kvf + 1)
    return np.clip(flux, -limit, limit) / dt


def advection(fraction, fx, fy, periodic):
    """Net inflow of tracked water in kg s-1, with fluxes in kg s-1 at the cell centres.

    The water that crosses a side has the composition of the cell where it comes from
    (upwind or donor cell scheme). Nothing comes in from outside the domain.
    """
    if periodic:
        fx = np.concatenate([fx[:, -1:], fx, fx[:, :1]], axis=1)
        around = np.concatenate([fraction[:, -1:], fraction, fraction[:, :1]], axis=1)
    else:
        fx, around = (np.pad(a, ((0, 0), (1, 1))) for a in (fx, fraction))
    side = (fx[:, :-1] + fx[:, 1:]) / 2  # eastward, [lat, lon + 1]
    through = np.where(side > 0, side * around[:, :-1], side * around[:, 1:])
    inflow = through[:, :-1] - through[:, 1:]

    fy, around = (np.pad(a, ((1, 1), (0, 0))) for a in (fy, fraction))
    side = (fy[:-1] + fy[1:]) / 2  # northward, [lat + 1, lon]
    through = np.where(side > 0, side * around[1:], side * around[:-1])
    return inflow + through[1:] - through[:-1]


def step(tracked, fluxes, down, start, end, tag, grid, dt, kvf, backward):
    """Move tracked water one step, forward or backward in time.

    Arguments:
        tracked: tracked water at the start of the step (kg m-2, dict of two layers)
        fluxes, down: horizontal and vertical fluxes in the middle of the step
        start, end: all water at the start and end of the step. Backward in time, the start
            is later than the end
        tag: which part of the cells is in the region (0 outside the event)

    Returns:
        the new tracked water, and what happened in this step (kg m-2): tagged, found,
        left_domain, lost, gained
    """
    sign = -1 if backward else 1
    down = sign * down
    fraction = {layer: np.minimum(tracked[layer] / start[layer], 1) for layer in LAYERS}
    share = {layer: start[layer] / (start["upper"] + start["lower"]) for layer in LAYERS}
    rain = {layer: fluxes["precip"] * share[layer] for layer in LAYERS}

    # Backward, water appears where it rains and is found where it evaporates.
    # Forward it is the other way round.
    if backward:
        source = {layer: tag * rain[layer] for layer in LAYERS}
        sink = {"upper": 0, "lower": fluxes["evap"] * fraction["lower"]}
    else:
        source = {"upper": 0, "lower": tag * fluxes["evap"]}
        sink = {layer: rain[layer] * fraction[layer] for layer in LAYERS}

    exchange = np.where(down >= 0, down * fraction["upper"], down * fraction["lower"])
    exchange = exchange + kvf * np.abs(down) * (fraction["upper"] - fraction["lower"])

    new = {}
    for layer in LAYERS:
        inflow = advection(
            fraction[layer],
            sign * fluxes["fx_" + layer],
            sign * fluxes["fy_" + layer],
            grid.periodic,
        )
        vertical = exchange if layer == "lower" else -exchange
        new[layer] = tracked[layer] + dt * (
            inflow / grid.area + vertical + source[layer] - sink[layer]
        )

    # Water that reaches the edge leaves the domain
    edge = grid.edge(down.shape)
    left_domain = np.where(edge, new["upper"] + new["lower"], 0)
    for layer in LAYERS:
        new[layer] = np.where(edge, 0, new[layer])

    # A layer can't have more tracked water than water: move the excess to the other layer
    excess = {layer: np.maximum(new[layer] - end[layer], 0) for layer in LAYERS}
    new["lower"] = new["lower"] - excess["lower"] + excess["upper"]
    new["upper"] = new["upper"] - excess["upper"] + excess["lower"]

    # Whatever is still impossible is cut off, and counted
    gained = sum(np.maximum(-new[layer], 0) for layer in LAYERS)
    new = {layer: np.maximum(new[layer], 0) for layer in LAYERS}
    lost = sum(np.maximum(new[layer] - end[layer], 0) for layer in LAYERS)
    new = {layer: np.minimum(new[layer], end[layer]) for layer in LAYERS}

    return new, {
        "tagged": dt * (source["upper"] + source["lower"]),
        "found": dt * (sink["upper"] + sink["lower"]),
        "left_domain": left_domain,
        "lost": lost,
        "gained": gained,
    }
