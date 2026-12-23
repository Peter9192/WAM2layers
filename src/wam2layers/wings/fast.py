"""A fast engine: `forward` and `backward` of moves.py again, compiled with numba.

    flow.track(rain=tag, engine=fast)

There is no physics here. The moves of a step are divided by the water that they start
from. That gives seven numbers per cell, whatever the processes were:

    new[cell] = stay * old[cell] + the six neighbours, each times its own number

Backward uses the same moves with from and to swapped. The tags are last in memory, so
one processor instruction does 4 to 8 of them at once: many tags cost little more than one.

The step exists twice now, here and in moves.py, and an older copy was 39% wrong before
somebody looked. tests/wings/test_fast.py compares them, and checks that it can fail.
"""

import numba
import numpy as np

from ..moves import EAST, SOUTH, UP

AXES = (UP, SOUTH, EAST)
MOST_THREADS = 8  # more don't help: the memory is the bottleneck, not the processor
WORK = 20_000  # numbers per thread; for less work, starting a thread takes longer


def weights(moves, back=False):
    """What each cell gets, per unit in itself and its neighbours: [7, L, M, N].

    The order is: itself, the one below, above, north, south, west and east. Forward, the
    unit is a kg of tagged water. Backward it is a chance; that is the transpose.
    """
    per_kg = np.divide(1, moves.kept, out=np.zeros_like(moves.kept), where=moves.kept > 0)
    stay, rows = moves.kept - moves.rain - moves.edge_out, []
    for axis in AXES:
        pairs = [(on, off) for a, on, off in moves.between.values() if a == axis]
        on = sum((p[0] for p in pairs), np.zeros_like(stay))  # to the next cell
        off = np.roll(sum((p[1] for p in pairs), np.zeros_like(stay)), 1, axis)
        # Now off is what a cell gives to the one before it
        stay = stay - on - off
        if back:  # what this cell gives away, per kg of its own
            rows += [off * per_kg, on * per_kg]
        else:  # what the neighbour gives, per kg of the neighbour
            rows += [np.roll(on * per_kg, 1, axis), np.roll(off * per_kg, -1, axis)]
    return np.stack([stay * per_kg, *rows])


def arrays(moves, back):
    """The numbers of one step: weights, what goes into the books, and what is new.

    They are kept with the moves, so a second question doesn't make them again.
    """
    kept = moves.__dict__.setdefault("_fast", {})
    if back not in kept:
        per_kg = np.divide(1, moves.kept, out=np.zeros_like(moves.kept), where=moves.kept > 0)
        if back:
            old = np.stack([moves.evaporation, moves.edge_in, moves.appeared])
            enters, tagged = moves.rain * per_kg, moves.rain.sum(0)
        else:
            old = np.stack([moves.rain * per_kg, moves.edge_out * per_kg])
            enters, tagged = moves.evaporation, moves.evaporation.sum(0)
        kept[back] = (weights(moves, back), old, enters, tagged)
    return kept[back]


@numba.njit(inline="always")
def add(out, times, values):
    """out += times * values, for all tags; most cells have no rain or no edge."""
    if times != 0:
        for t in range(len(out)):
            out[t] += times * values[t]


@numba.njit(parallel=True, fastmath={"contract"}, cache=True)
def step(old, new, tag, w, enters, tagged, leaves, books, all_tagged):
    """One step for all tags; old and new are [L, M, N, tag]."""
    L, M, N, T = old.shape
    for row in numba.prange(M):
        m = np.int64(row)  # signed, so that m - 1 can be -1: numba counts rows unsigned
        for z in range(L):
            for n in range(N):
                a, b, c, d, e, f, g = w[:, z, m, n]
                here, out, part = old[z, m, n], new[z, m, n], tag[m, n]
                # An outer side has weight 0, so the cell on the other end doesn't matter
                below, above = old[z - 1, m, n], old[(z + 1) % L, m, n]
                north, south = old[z, m - 1, n], old[z, (m + 1) % M, n]
                west, east = old[z, m, n - 1], old[z, m, (n + 1) % N]
                for t in range(T):
                    out[t] = (
                        a * here[t] + b * below[t] + c * above[t]
                        + d * north[t] + e * south[t] + f * west[t] + g * east[t]
                    )  # fmt: skip
                add(out, enters[z, m, n], part)
                for k in range(len(leaves)):
                    add(books[k][m, n], leaves[k, z, m, n], here)
        for n in range(N):
            add(all_tagged[m, n], tagged[m, n], tag[m, n])


@numba.njit(parallel=True, fastmath={"contract"}, cache=True)
def book(total, amount, values):
    L, M, N, _ = values.shape
    for m in numba.prange(M):
        for z in range(L):
            for n in range(N):
                add(total[m, n], amount[z, m, n], values[z, m, n])


def advance(moves, old, tag, books, back):
    w, leaves, enters, tagged = arrays(moves, back)
    names = ("found", "edge", "appeared") if back else ("found", "edge")
    old, tag = np.ascontiguousarray(old), np.ascontiguousarray(tag)
    new, before = np.empty_like(old), numba.get_num_threads()
    numba.set_num_threads(min(before, MOST_THREADS, 1 + old.size // WORK))
    try:
        into = tuple(books[n] for n in names)
        step(old, new, tag, w, enters, tagged, leaves, into, books["tagged"])
        if back:
            book(books["vanished"], moves.vanished, new)
    finally:
        numba.set_num_threads(before)
    return new


def forward(moves, kg, tag, books):
    """See moves.forward."""
    return advance(moves, kg, tag, books, back=False)


def backward(moves, chance, tag, books):
    """See moves.backward."""
    return advance(moves, chance, tag, books, back=True)
