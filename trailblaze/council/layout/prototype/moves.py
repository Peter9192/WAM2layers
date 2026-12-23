"""Where all water goes in one time step. Needs only numpy.

Everything is in kg per step and never negative; there are no signs for directions. Arrays have the size of the
grid [layer, latitude, longitude]: layers from the ground up, latitude from north to south. Between two
neighbours along an axis there are two numbers, both stored at the first cell: `on` goes from this cell to the next one
(up, south or east), `back` comes from the next cell to this one. Playing the film backward swaps from and to.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

UP, SOUTH, EAST = 0, 1, 2  # the axes, named after the way to the next cell

PROCESSES = {  # name: equation, one sentence. Pages and documentation read them here
    "wind east-west": ("dt * F * side", "Wind carries water through the side, out of the cell it blows from."),
    "wind north-south": ("dt * F * side", "Wind carries water through the side, out of the cell it blows from."),
    "exchange": ("cumsum(need)", "What the layers below lack comes down from above; what they have too much goes up."),
    "mixing": ("mixing * |exchange|", "Draughts swap equal amounts of water between the layers."),
    "rain": ("dt * P * W / sum(W)", "Rain takes water from every layer, most from the wettest."),
    "evaporation": ("dt * E", "Water evaporates from the ground into the lowest layer."),
    "edge": ("dt * F * side", "Wind carries water into or out of the domain."),
    "unexplained": ("after - before - all of the above", "The weather data have more or less water than the rest explains."),
}


@dataclass
class Moves:
    before: np.ndarray  # water in each cell at the start
    after: np.ndarray  # and at the end
    between: dict  # process: (axis, on, back)
    rain: np.ndarray
    evaporation: np.ndarray
    edge_out: np.ndarray
    edge_in: np.ndarray
    appeared: np.ndarray  # in the data, without a reason
    vanished: np.ndarray
    held_back: float = 0.0  # wind that could not blow, because a cell can't give or take that much; part of the wind

    @cached_property
    def reverse(self):
        """The same water, with the film played backward: from and to change places, and nothing else does."""
        between = {name: (axis, back, on) for name, (axis, on, back) in self.between.items()}
        return Moves(self.after, self.before, between, self.evaporation, self.rain, self.edge_in, self.edge_out,
                     self.vanished, self.appeared, self.held_back)  # fmt: skip


def leaving(between, edge_out):
    return sum((on + np.roll(back, 1, axis) for axis, on, back in between), edge_out)


def make_moves(before, after, east, south, rain, evaporation, mixing=3, seconds=None, wraps=False):
    """All physics. before, after [L, M, N] kg; rain, evaporation [M, N] kg.

    east [L, M, N + 1] and south [L, M + 1, N] are kg through the sides, outer sides included; negative is west or
    north. wraps: east of the last cell comes the first one. mixing: a number, or a function (water, net, seconds) -> kg.
    """
    # Rain leaves each layer in proportion to its water. The smallest of both waters, because it must be there
    # at the start (forward) and at the end (backward).
    held = np.minimum(before, after)
    column = held.sum(0)
    rains = held * np.divide(rain, column, out=np.zeros_like(column), where=column > 0)
    evaporates = np.zeros_like(before)
    evaporates[0] = evaporation
    give, take = before - rains, after - evaporates
    if min(give.min(), take.min()) < 0:
        raise ValueError("More rain or evaporation in one step than the air holds")

    def limited(may_give, may_take):
        winds, blocked = {}, 0.0
        edge_out, edge_in = np.zeros_like(before), np.zeros_like(before)
        for name, axis, side in (("wind east-west", EAST, east), ("wind north-south", SOUTH, south)):
            first, rest = np.split(side, [1], axis)  # the outer side in the west or north, and those after each cell
            last = [slice(None)] * 3
            last[axis] = slice(-1, None)
            start = [slice(None)] * 3
            start[axis] = slice(0, 1)
            on, back = np.maximum(rest, 0), np.maximum(-rest, 0)
            if axis == SOUTH or not wraps:
                edge_out[tuple(last)] += on[tuple(last)] * may_give[tuple(last)]
                edge_in[tuple(last)] += back[tuple(last)] * may_take[tuple(last)]
                edge_out[tuple(start)] += np.maximum(-first, 0) * may_give[tuple(start)]
                edge_in[tuple(start)] += np.maximum(first, 0) * may_take[tuple(start)]
                on[tuple(last)] = back[tuple(last)] = 0
            next_gives, next_takes = np.roll(may_give, -1, axis), np.roll(may_take, -1, axis)
            real_on, real_back = on * np.minimum(may_give, next_takes), back * np.minimum(next_gives, may_take)
            blocked += (on - real_on + back - real_back).sum()
            winds[name] = (axis, real_on, real_back)
        return winds, edge_out, edge_in, blocked

    # No cell gives more than it had, or receives more than it has afterwards. Then shares are between 0 and 1.
    one = np.ones_like(before)
    winds, edge_out, edge_in, _ = limited(one, one)
    out = leaving(winds.values(), edge_out)
    into = leaving([(a, back, on) for a, on, back in winds.values()], edge_in)
    blown = out.sum()
    if (out > give).any() or (into > take).any():
        winds, edge_out, edge_in, blocked = limited(give / np.maximum(out, give), take / np.maximum(into, take))
        out = leaving(winds.values(), edge_out)
        into = leaving([(a, back, on) for a, on, back in winds.values()], edge_in)
    else:
        blocked = 0.0

    # The exchange between the layers explains as much of the change as it can. What is then left of a column is
    # spread over its layers in proportion to their water.
    need = after - before - (into + evaporates - out - rains)
    mean = (before + after) / 2
    need -= mean / mean.sum(0) * need.sum(0)
    net = np.cumsum(need, axis=0)  # downward through the top of each layer
    net[-1] = 0
    room = np.maximum(np.minimum(give - out, take - into), 0)
    room[1:-1] /= 2  # layers in the middle have two neighbours
    room = np.minimum(room, np.roll(room, -1, 0))
    room[-1] = 0
    net = np.clip(net, -room, room)
    swap = mixing(mean, net, seconds) if callable(mixing) else mixing * abs(net)
    swap = np.minimum(swap, room - abs(net))  # it can't do more than mix completely; that changes no balance
    up, down = np.maximum(-net, 0), np.maximum(net, 0)

    between = winds | {"exchange": (UP, up, down), "mixing": (UP, swap, swap)}
    rest = after - before - (into + evaporates - out - rains) - (net - np.roll(net, 1, 0))
    return Moves(before, after, between, rains, evaporates, edge_out, edge_in,
                 np.maximum(rest, 0), np.maximum(-rest, 0), blocked / max(blown, 1e-300))  # fmt: skip


def changes(moves, share):
    """What each process adds to the tagged water in each cell, in kg. share [L, M, N, tag]: tagged part of the water."""
    result = {}
    for name, (axis, on, back) in moves.between.items():
        net = back[..., None] * np.roll(share, -1, axis) - on[..., None] * share
        result[name] = net - np.roll(net, 1, axis)
    result["rain"] = -moves.rain[..., None] * share
    result["edge"] = -moves.edge_out[..., None] * share
    return result


def carry(moves, share, tag):
    """The tagged water that arrives in the cells [L, M, N, tag], on the ground and over the edge [M, N, tag]."""
    change = changes(moves, share)
    cells = (moves.before - moves.vanished)[..., None] * share + sum(change.values()) + moves.evaporation[..., None] * tag
    return cells, -change["rain"].sum(0), -change["edge"].sum(0)


def part(kg, water):
    return np.divide(kg, water[..., None], out=np.zeros_like(kg), where=water[..., None] > 0)


# The two functions below are all that ever touches the tags. A faster engine is a module with the same two functions.
# books: found, edge, appeared, vanished and tagged, each [M, N, tag] in kg; a step adds to them.


def forward(moves, kg, tag, books):
    """kg of tagged water in each cell [L, M, N, tag], one step later. tag [M, N, tag]: tagged part of the evaporation.

    Water that vanishes from the data leaves its tag behind; water that appears has no tag.
    """
    cells, ground, edge = carry(moves, part(kg, moves.before - moves.vanished), tag)
    books["found"] += ground
    books["edge"] += edge
    books["tagged"] += moves.evaporation.sum(0)[..., None] * tag
    return cells


def backward(moves, chance, tag, books):
    """The transpose of forward. chance [L, M, N, tag]: the part of the water here that becomes the tagged rain."""
    cells, ground, edge = carry(moves.reverse, chance, tag)
    earlier = part(cells, moves.before - moves.vanished)
    books["found"] += ground
    books["edge"] += edge
    books["tagged"] += moves.rain.sum(0)[..., None] * tag
    books["appeared"] += (moves.appeared[..., None] * chance).sum(0)
    books["vanished"] += (moves.vanished[..., None] * earlier).sum(0)
    return earlier
