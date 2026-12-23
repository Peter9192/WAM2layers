"""Throwaway prototype of design B: the ledger of one step, and following tags through it.

A ledger says how many kg of water went from where to where in one step. Air is an array
[layer, latitude, longitude], from the surface up and from north to south. All in kg per cell.
"""

from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_array

# Where a move goes, seen from the cell that the water leaves: (layer, row, column)
MOVES = {
    "stay": (0, 0, 0),
    "east": (0, 0, 1),
    "west": (0, 0, -1),
    "north": (0, -1, 0),
    "south": (0, 1, 0),
    "up": (1, 0, 0),
    "down": (-1, 0, 0),
}


class Air(NamedTuple):
    """The weather during one step."""

    water0: np.ndarray  # kg in each cell at the start, [L, M, N]
    water1: np.ndarray  # kg at the end, [L, M, N]
    east: np.ndarray  # kg/s through the east side of each cell, [L, M, N]
    north: np.ndarray  # kg/s northward through the south side of each cell, [L, M, N]
    rain: np.ndarray  # kg/s, [M, N]
    evaporation: np.ndarray  # kg/s, [M, N]


class Ledger(NamedTuple):
    """All water of one step, in kg. For each cell: what leaves + stays = water0, and
    what arrives + stays = water1."""

    water0: np.ndarray
    water1: np.ndarray
    moves: dict  # {name in MOVES: kg that leaves each cell in that direction}
    rain: np.ndarray  # from each cell to the ground, [L, M, N]
    evaporation: np.ndarray  # from the ground into each cell, [L, M, N]
    appeared: np.ndarray  # water that the weather data don't explain, into each cell
    vanished: np.ndarray  # the same, out of each cell


def arrive(kg, move):
    """From an array of cells where water leaves to one of cells where it arrives."""
    out = np.zeros_like(kg)
    here = tuple(slice(max(-d, 0), kg.shape[i] - max(d, 0)) for i, d in enumerate(move))
    there = tuple(slice(max(d, 0), kg.shape[i] - max(-d, 0)) for i, d in enumerate(move))
    out[there] = kg[here]
    return out


def leave(kg, move):
    """The opposite of arrive: for each cell where water leaves, the value at its goal."""
    return arrive(kg, tuple(-d for d in move))


def divide(a, b):
    """a / b, and 0 where there is no water."""
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def make_ledger(air: Air, dt: float, mixing: float = 3) -> Ledger:
    """Write down where all water goes in one step of dt seconds. Knows no tags."""
    water0, water1 = air.water0, air.water1
    mean = (water0 + water1) / 2

    # Wind: through a side goes what the wind carries, out of the upwind cell
    west_side = arrive(air.east, MOVES["east"])
    north_side = arrive(air.north, MOVES["south"])
    moves = {
        "east": dt * np.maximum(air.east, 0),
        "west": dt * np.maximum(-west_side, 0),
        "north": dt * np.maximum(north_side, 0),
        "south": dt * np.maximum(-air.north, 0),
    }
    # Rain falls from all layers, and evaporation enters the lowest one
    rain = dt * air.rain * divide(mean, mean.sum(axis=0) * np.ones_like(mean))
    evaporation = np.zeros_like(mean)
    evaporation[0] = dt * air.evaporation

    # Exchange: what the layers below a level still need comes down through it. What the
    # whole column is short of is not exchange; it is shared out by the water in each layer
    arriving = sum(arrive(kg, MOVES[name]) for name, kg in moves.items())
    need = water1 - water0 - arriving + sum(moves.values()) + rain - evaporation
    need -= divide(water1, water1.sum(axis=0) * np.ones_like(mean)) * need.sum(axis=0)
    net = np.cumsum(need, axis=0)  # downward through the top of each layer; 0 at the top
    net[-1] = 0
    moves["up"] = np.maximum(-net, 0)
    moves["down"] = arrive(np.maximum(net, 0), MOVES["up"])  # it leaves the layer above

    # No cell gives more than it had, and none receives more than it ends up with
    fit = np.minimum(1, divide_or_one(water0, sum(moves.values()) + rain))
    moves, rain = {name: kg * fit for name, kg in moves.items()}, rain * fit
    arriving = sum(arrive(kg, MOVES[name]) for name, kg in moves.items())
    fit = np.minimum(1, divide_or_one(water1, arriving + evaporation))
    moves = {name: kg * leave(fit, MOVES[name]) for name, kg in moves.items()}
    evaporation = evaporation * fit

    # What stays is as much as both ends allow. The rest is water that nothing explains
    left = np.maximum(water0 - sum(moves.values()) - rain, 0)
    arriving = sum(arrive(kg, MOVES[name]) for name, kg in moves.items())
    new = np.maximum(water1 - arriving - evaporation, 0)
    stay = np.minimum(left, new)
    vanished, appeared = left - stay, new - stay

    # Mixing: the same amount up and down, as far as both layers have it. It changes no
    # totals, so it can't break the balance
    sides = np.full((len(mean), 1, 1), 2.0)
    sides[[0, -1]] = 1
    spare = stay / sides
    mixed = np.minimum(mixing * np.abs(net), np.minimum(spare, leave(spare, MOVES["up"])))
    moves["up"] = moves["up"] + mixed
    moves["down"] = moves["down"] + arrive(mixed, MOVES["up"])
    moves["stay"] = stay - mixed - arrive(mixed, MOVES["up"])
    return Ledger(water0, water1, moves, rain, evaporation, appeared, vanished)


def divide_or_one(a, b):
    return np.divide(a, b, out=np.ones_like(a), where=b > 0)


class Shares(NamedTuple):
    """The ledger divided by the water that was tagged: sparse matrices, one row per goal.

    move: which part of the tag in each cell goes to each cell, [cells, cells]
    ground: which part goes to the ground, [columns, cells]
    unexplained: which part goes to water that nothing explains, [columns, cells]
    new: how many kg get a tag if everything is tagged, [cells, columns]
    """

    move: csr_array
    ground: csr_array
    unexplained: csr_array
    new: csr_array


def make_shares(ledger: Ledger, backward: bool, unexplained="own", dtype=np.float64) -> Shares:
    """Forward, divide by the water before the step; backward, by the water after it.

    That is the only difference between the two directions. Both use the same kg, so one
    is the transpose of the other.
    """
    if backward:  # tagged rain goes back to where it came from
        water, own, ground = ledger.water1, ledger.appeared, ledger.evaporation
        new = ledger.rain
    else:
        water, own, ground = ledger.water0, ledger.vanished, ledger.rain
        new = ledger.evaporation
    if unexplained == "spread":  # treat it like the rest of the water in the cell
        water, own = water - own, 0 * own
    per_kg = divide(np.ones_like(water), water)

    layers, size = len(water), water.size
    cells = np.arange(size, dtype=np.int32).reshape(water.shape)
    if backward:
        numbers = [ledger.moves[n] * leave(per_kg, d) for n, d in MOVES.items()]
        sources = [leave(cells, d) for d in MOVES.values()]
    else:
        numbers = [arrive(ledger.moves[n] * per_kg, d) for n, d in MOVES.items()]
        sources = [arrive(cells, d) for d in MOVES.values()]

    def matrix(numbers, sources, columns):
        data, source = (np.stack(a, axis=-1).reshape(-1) for a in (numbers, sources))
        rows = len(data) // len(numbers)
        starts = np.arange(rows + 1, dtype=np.int32) * len(numbers)
        return csr_array((data.astype(dtype), source, starts), shape=(rows, columns))

    column = np.broadcast_to(cells[0], water.shape).copy()
    return Shares(
        matrix(numbers, sources, size),
        matrix(list(ground * per_kg), list(cells), size),
        matrix(list(own * per_kg), list(cells), size),
        matrix([new], [column], size // layers),
    )
