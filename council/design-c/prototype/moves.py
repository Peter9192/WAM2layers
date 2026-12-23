"""Prototype of the core of design C: the moves of all water, and following tagged water.

Runs on numpy only. Units: kg per grid cell and per step. Dimensions: L layers from the bottom up, M latitudes
from north to south, N longitudes; tags come first: [..., L, M, N].
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Moves:
    """All water that moves in one time step: from where, to where, how many kg.

    before + everything that comes in - everything that goes out = after, exactly, in every cell.
    `unexplained` is whatever is needed for that.
    """

    before: np.ndarray  # water in each cell at the start [L, M, N]
    after: np.ndarray  # and at the end [L, M, N]
    east: np.ndarray  # through the west side of each cell and the last east side; + is east [L, M, N+1]
    south: np.ndarray  # through the north side of each cell and the last south side; + is south [L, M+1, N]
    up: np.ndarray  # from each layer to the one above it, >= 0 [L-1, M, N]
    down: np.ndarray  # and back, >= 0 [L-1, M, N]
    from_ground: np.ndarray  # evaporation, >= 0 [L, M, N]
    to_ground: np.ndarray  # rain, >= 0 [L, M, N]
    unexplained: np.ndarray  # + appears, - disappears [L, M, N]
    periodic: bool = False

    def reversed(self):
        """The same water, with the film played backward."""
        return Moves(
            self.after, self.before, -self.east, -self.south, self.down, self.up,
            self.to_ground, self.from_ground, -self.unexplained, self.periodic,
        )  # fmt: skip


def make_moves(before, after, east, south, rain, evaporation, mixing, periodic=False):
    """Complete the table: rain per layer, exchange between layers, and what stays unexplained.

    All in kg per step; rain and evaporation [M, N]. mixing(net) gives the extra exchange, both ways, from the
    net exchange, for example lambda net: 3 * abs(net).
    """
    mean = (before + after) / 2
    held = np.minimum(before, after)  # the same forward and backward
    to_ground = rain * held / held.sum(0)  # rain takes from each layer in proportion to its water
    from_ground = np.zeros_like(before)
    from_ground[0] = evaporation

    # No cell gives more than it had, or receives more than it has afterwards.
    give, take = before - to_ground, after - from_ground
    if min(give.min(), take.min()) < 0:
        raise ValueError("More rain or evaporation in one step than the air holds: take a shorter step")
    leaving, arriving = outflow(east, south), outflow(-east, -south)
    may_give = give / np.maximum(leaving, give)  # 1 if there is enough
    may_take = take / np.maximum(arriving, take)
    east, south, held_back = hold_back(east, south, may_give, may_take, periodic)
    leaving, arriving = outflow(east, south), outflow(-east, -south)

    # The exchange between the layers explains as much of the change as it can. What is then left of a column is
    # spread over its layers, in proportion to their water.
    residual = after - before - (arriving + from_ground - leaving - to_ground)
    spread = mean / mean.sum(0) * residual.sum(0)
    net = np.cumsum(residual - spread, axis=0)[:-1]  # downward
    room = np.maximum(np.minimum(give - leaving, take - arriving), 0)
    sides = np.full((len(before), 1, 1), 2.0)
    sides[0] = sides[-1] = 1
    limit = np.minimum((room / sides)[:-1], (room / sides)[1:])
    net = np.clip(net, -limit, limit)
    extra = np.minimum(mixing(net), limit - abs(net))
    down, up = np.maximum(net, 0) + extra, np.maximum(-net, 0) + extra

    into = np.zeros_like(before)
    into[:-1] += net
    into[1:] -= net
    return Moves(before, after, east, south, up, down, from_ground, to_ground, residual - into, periodic), held_back


def outflow(east, south):
    """What leaves each cell through its four sides."""
    return (
        np.maximum(-east[..., :-1], 0) + np.maximum(east[..., 1:], 0)
        + np.maximum(-south[..., :-1, :], 0) + np.maximum(south[..., 1:, :], 0)
    )  # fmt: skip


def pad(field, periodic, outside):
    """Add a column of cells on both sides, and a row; outside the domain they have a fixed value."""
    first, last = (field[..., -1:], field[..., :1]) if periodic else 2 * (np.full_like(field[..., :1], outside),)
    row = np.full_like(field[..., :1, :], outside)
    return np.concatenate([first, field, last], -1), np.concatenate([row, field, row], -2)


def upstream(field, east, south, periodic, outside=0.0):
    """The value in the cell that the water comes from, at each side."""
    x, y = pad(field, periodic, outside)
    return np.where(east > 0, x[..., :-1], x[..., 1:]), np.where(south > 0, y[..., :-1, :], y[..., 1:, :])


def hold_back(east, south, may_give, may_take, periodic):
    giver_x, giver_y = upstream(may_give, east, south, periodic, 1.0)
    taker_x, taker_y = upstream(may_take, -east, -south, periodic, 1.0)
    # -0.0 > 0 is False for both directions, but then nothing moves
    x, y = east * np.minimum(giver_x, taker_x), south * np.minimum(giver_y, taker_y)
    return x, y, abs(east - x).sum() + abs(south - y).sum()


def changes(tagged, moves, unexplained="apart"):
    """What each process does to the tagged water, in kg. The step only adds these up.

    unexplained: "apart" (it is an address of its own) or "like its surroundings" (water that disappears without
    a reason went where the rest of the cell went; backward: it came from where the rest came from).
    """
    vanishes = np.maximum(-moves.unexplained, 0)
    if unexplained == "apart":
        share = tagged / moves.before  # water is well mixed within a cell
    else:
        share, vanishes = tagged / (moves.before - vanishes), 0 * vanishes
    from_x, from_y = upstream(share, moves.east, moves.south, moves.periodic)
    east, south = moves.east * from_x, moves.south * from_y
    down, up = moves.down * share[..., 1:, :, :], moves.up * share[..., :-1, :, :]
    exchange = np.zeros_like(tagged)
    exchange[..., :-1, :, :] += down - up
    exchange[..., 1:, :, :] += up - down
    return {
        "wind": east[..., :-1] - east[..., 1:] + south[..., :-1, :] - south[..., 1:, :],
        "exchange": exchange,
        "to ground": -moves.to_ground * share,
        "unexplained": -vanishes * share,
    }, through_edge(east, south, moves.periodic)


def through_edge(east, south, periodic):
    """What leaves the domain, in the cells at the edge."""
    edge = np.zeros(east.shape[:-1] + south.shape[-1:])
    edge[..., 0, :] -= south[..., 0, :]
    edge[..., -1, :] += south[..., -1, :]
    if not periodic:
        edge[..., 0] -= east[..., 0]
        edge[..., -1] += east[..., -1]
    return edge


def follow(moves, tag, start=None, backward=False, unexplained="apart"):
    """Follow tagged water through a list of moves.

    tag(i) is which part of the water that enters from the ground in step i is tagged [..., M, N]; backward, that
    is the rain. Returns kg: to_ground (where it ends), edge, unexplained [..., M, N], and in_air [..., L, M, N].
    """
    order = range(len(moves))[::-1] if backward else range(len(moves))
    out, tagged = None, start
    for i in order:
        table = moves[i].reversed() if backward else moves[i]
        new = np.expand_dims(np.asarray(tag(i), dtype=float), -3) * table.from_ground
        if tagged is None:
            tagged = np.zeros_like(new)
        if out is None:
            zero = np.zeros_like(tagged[..., 0, :, :])
            out = {"tagged": zero + tagged.sum(-3), "to ground": zero, "edge": zero, "unexplained": zero}
        change, edge = changes(tagged, table, unexplained)
        tagged = tagged + sum(change.values()) + new
        out = {
            "tagged": out["tagged"] + new.sum(-3),
            "to ground": out["to ground"] - change["to ground"].sum(-3),
            "edge": out["edge"] + edge.sum(-3),
            "unexplained": out["unexplained"] - change["unexplained"].sum(-3),
        }
    return out | {"in air": tagged}
