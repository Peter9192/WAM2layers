"""Where all water goes in one time step. Needs only numpy.

Everything is in kg per step and never negative; there are no signs for directions.
Arrays have the size of the grid [layer, latitude, longitude]: layers from the ground
up, latitude from north to south. Between two neighbours along an axis there are two
numbers, both stored at the first cell: `on` goes from this cell to the next one (up,
south or east), `back` comes from the next cell to this one. Playing the film backward
swaps from and to.

Water in a cell is well mixed: what leaves has the same tagged part as what stays
("upwind"). That smears the tag, more so on coarse grids. Schemes that smear less
(MPDATA) depend on the tag itself. Then forward and backward no longer agree, and many
tags can't share one set of moves. Finer cells are the cure.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

UP, SOUTH, EAST = 0, 1, 2  # the axes, named after the way to the next cell

WIND = "Wind carries water through the side, out of the cell it blows from."
PROCESSES = {  # name: (equation, one sentence); pages and documentation read them here
    "wind east-west": ("dt * F * side", WIND),
    "wind north-south": ("dt * F * side", WIND),
    "exchange": (
        "cumsum(need)",
        "What the layers below lack comes down; what they have too much goes up.",
    ),
    "mixing": (
        "mixing * |exchange|",
        "Draughts swap equal amounts of water between the layers.",
    ),
    "rain": ("dt * P * W / sum(W)", "Rain takes water from every layer, by its water."),
    "evaporation": ("dt * E", "Water evaporates into the lowest layer."),
    "edge": ("dt * F * side", "Wind carries water into or out of the domain."),
    "unexplained": (
        "after - before - all of the above",
        "The weather data have more or less water than the rest explains.",
    ),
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
    held_back: float = 0.0  # part of the wind that asked more than a cell can give

    @cached_property
    def kept(self):
        """The water that the moves start from: all, but for what vanishes."""
        return self.before - self.vanished

    @cached_property
    def reverse(self):
        """The same water, with the film played backward: from and to change places."""
        between = {n: (axis, back, on) for n, (axis, on, back) in self.between.items()}
        return Moves(
            before=self.after,
            after=self.before,
            between=between,
            rain=self.evaporation,
            evaporation=self.rain,
            edge_out=self.edge_in,
            edge_in=self.edge_out,
            appeared=self.vanished,
            vanished=self.appeared,
            held_back=self.held_back,
        )


def ratio(a, b):
    """a / b, and 0 where b is 0: an empty cell has no tagged part."""
    b = np.broadcast_to(b, np.broadcast_shapes(np.shape(a), np.shape(b)))
    return np.divide(a, b, out=np.zeros(b.shape), where=b > 0)


def make_moves(
    before, after, east, south, rain, evaporation, mixing=3, seconds=None, wraps=False
):
    """All physics: the moves of one step, from the water, winds, rain and evaporation.

    before, after [L, M, N] and rain, evaporation [M, N] in kg. east [L, M, N + 1] and
    south [L, M + 1, N] are kg through the sides, outer sides included; negative is
    west or north. wraps: east of the last cell comes the first one. mixing: a number,
    or a function (water, net, seconds) -> kg [L, M, N] through the top of each layer.
    There is no known reason for the usual 3; try others.
    """
    # Rain leaves each layer in proportion to its water. The smaller of both waters is a
    # choice: a layer that dries out, or fills up, gives little rain. (The water at the
    # start alone would also close the books: only that water has to be there.)
    held = np.minimum(before, after)
    column = held.sum(0)
    rains = held * ratio(rain, column)
    evaporates = np.zeros_like(before)
    evaporates[0] = evaporation
    give, take = before - rains, after - evaporates
    if min(give.min(), take.min()) < 0 or (rain[column <= 0] > 0).any():
        raise ValueError("More rain or evaporation in one step than the air holds")

    def limited(may_give, may_take):
        winds, blocked = {}, 0.0
        edge_out, edge_in = np.zeros_like(before), np.zeros_like(before)
        sides = (("wind east-west", EAST, east), ("wind north-south", SOUTH, south))
        for name, axis, side in sides:
            start = (slice(None),) * axis + (slice(0, 1),)  # the first row or column
            last = (slice(None),) * axis + (slice(-1, None),)
            first, rest = np.split(side, [1], axis)  # first: the outer side before it
            on, back = np.maximum(rest, 0), np.maximum(-rest, 0)
            if axis == SOUTH or not wraps:
                edge_out[last] += on[last] * may_give[last]
                edge_in[last] += back[last] * may_take[last]
                edge_out[start] += np.maximum(-first, 0) * may_give[start]
                edge_in[start] += np.maximum(first, 0) * may_take[start]
                on[last] = back[last] = 0
            next_gives, next_takes = (
                np.roll(x, -1, axis) for x in (may_give, may_take)
            )
            real_on = on * np.minimum(may_give, next_takes)
            real_back = back * np.minimum(next_gives, may_take)
            blocked += (on - real_on + back - real_back).sum()
            winds[name] = (axis, real_on, real_back)
        out = sum((n + np.roll(b, 1, a) for a, n, b in winds.values()), edge_out)
        into = sum((b + np.roll(n, 1, a) for a, n, b in winds.values()), edge_in)
        return winds, edge_out, edge_in, out, into, blocked

    # No cell gives more than it had, or receives more than it has afterwards. Then the
    # tagged part of the water stays between 0 and 1, forward and backward.
    one = np.ones_like(before)
    winds, edge_out, edge_in, out, into, blocked = limited(one, one)
    blown = out.sum()
    if (out > give).any() or (into > take).any():
        may_give = ratio(give, np.maximum(out, give))
        may_take = ratio(take, np.maximum(into, take))
        winds, edge_out, edge_in, out, into, blocked = limited(may_give, may_take)

    # The exchange between the layers explains as much of the change as it can. What is
    # then left of a column is spread over its layers in proportion to their water:
    # nothing in the data says which layer is wrong.
    need = after - before - (into + evaporates - out - rains)
    mean = (before + after) / 2
    need -= mean * ratio(need.sum(0), mean.sum(0))
    net = np.cumsum(need, axis=0)  # downward through the top of each layer
    net[-1] = 0
    # Both ways together can at most empty the smaller of the two layers. A layer in the
    # middle has two neighbours, so each gets half; otherwise thin layers go negative.
    room = np.maximum(np.minimum(give - out, take - into), 0)
    room[1:-1] /= 2
    room = np.minimum(room, np.roll(room, -1, 0))
    room[-1] = 0
    net = np.clip(net, -room, room)
    swap = mixing(mean, net, seconds) if callable(mixing) else mixing * abs(net)
    swap = np.minimum(swap, room - abs(net))  # it can't do more than mix completely
    up, down = np.maximum(-net, 0), np.maximum(net, 0)

    between = winds | {"exchange": (UP, up, down), "mixing": (UP, swap, swap)}
    rest = after - before - (into + evaporates - out - rains)
    rest -= net - np.roll(net, 1, 0)
    return Moves(
        before, after, between, rains, evaporates, edge_out, edge_in,
        appeared=np.maximum(rest, 0), vanished=np.maximum(-rest, 0),
        held_back=float(ratio(blocked, blown)),
    )  # fmt: skip


def changes(moves, share):
    """What each process adds to the tagged water in each cell, in kg.

    share [L, M, N, tag]: the tagged part of the water. With moves.reverse, "rain" is
    what leaves through the ground when the film plays backward: the evaporation.
    """
    result = {}
    for name, (axis, on, back) in moves.between.items():
        net = back[..., None] * np.roll(share, -1, axis) - on[..., None] * share
        result[name] = net - np.roll(net, 1, axis)
    result["rain"] = -moves.rain[..., None] * share
    result["edge"] = -moves.edge_out[..., None] * share
    return result


def carry(moves, share, tag):
    """Tagged water that arrives in the cells, on the ground and over the edge."""
    change = changes(moves, share)
    cells = moves.kept[..., None] * share + sum(change.values())
    cells += moves.evaporation[..., None] * tag
    return cells, -change["rain"].sum(0), -change["edge"].sum(0)


# These two functions are all that ever touches the tags. A faster engine is a module
# with the same two. books: found, edge, appeared, vanished and tagged, each [M, N, tag]
# in kg; a step adds to them.


def forward(moves, kg, tag, books):
    """kg of tagged water in each cell [L, M, N, tag], one step later.

    tag [M, N, tag]: the tagged part of the evaporation. Water that vanishes from the
    data leaves its tag behind; water that appears has no tag. That is an accounting
    rule, not physics: errors in the data that cancel later do no harm, and lasting
    errors stay visible.
    """
    cells, ground, edge = carry(moves, ratio(kg, moves.kept[..., None]), tag)
    books["found"] += ground
    books["edge"] += edge
    books["tagged"] += moves.evaporation.sum(0)[..., None] * tag
    return cells


def backward(moves, chance, tag, books):
    """The transpose of forward, with the film played backward.

    chance [L, M, N, tag]: the part of the water here that becomes the tagged rain.
    """
    cells, ground, edge = carry(moves.reverse, chance, tag)
    earlier = ratio(cells, moves.kept[..., None])
    books["found"] += ground
    books["edge"] += edge
    books["tagged"] += moves.rain.sum(0)[..., None] * tag
    books["appeared"] += (moves.appeared[..., None] * chance).sum(0)
    books["vanished"] += (moves.vanished[..., None] * earlier).sum(0)
    return earlier
