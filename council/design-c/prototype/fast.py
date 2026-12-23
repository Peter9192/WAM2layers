"""Prototype of the fast engine: the same Moves, with the tags last in memory. Compared with changes()."""

import time

import numba as nb
import numpy as np
from moves import follow
from weather import all_moves, stored


@nb.njit(fastmath=True)
def add(out, tagged, amount, water):
    if amount > 0:
        for k in range(len(out)):
            out[k] += tagged[k] * (amount / water)


@nb.njit(parallel=True, cache=True, fastmath=True)
def advance(tagged, tag, before, stay, east, south, up, down, ground, rain, total, new):
    L, M, N, K = tagged.shape
    for j in nb.prange(M):
        for i in range(N):
            for l in range(L):  # noqa: E741
                out = new[l, j, i]
                f = stay[l, j, i] / before[l, j, i]
                here = tagged[l, j, i]
                r = rain[l, j, i] / before[l, j, i]
                for k in range(K):
                    out[k] = here[k] * f
                    total[j, i, k] += here[k] * r
                for k in range(K):
                    out[k] += tag[j, i, k] * ground[l, j, i]
                # what flows in through the four sides, and from the layers below and above
                if i > 0:
                    add(out, tagged[l, j, i - 1], east[l, j, i], before[l, j, i - 1])
                if i < N - 1:
                    add(out, tagged[l, j, i + 1], -east[l, j, i + 1], before[l, j, i + 1])
                if j > 0:
                    add(out, tagged[l, j - 1, i], south[l, j, i], before[l, j - 1, i])
                if j < M - 1:
                    add(out, tagged[l, j + 1, i], -south[l, j + 1, i], before[l, j + 1, i])
                if l > 0:
                    add(out, tagged[l - 1, j, i], up[l - 1, j, i], before[l - 1, j, i])
                if l < L - 1:
                    add(out, tagged[l + 1, j, i], down[l, j, i], before[l + 1, j, i])


def stays(m):
    leave = np.maximum(-m.east[..., :-1], 0) + np.maximum(m.east[..., 1:], 0)
    leave += np.maximum(-m.south[:, :-1], 0) + np.maximum(m.south[:, 1:], 0) + m.to_ground + np.maximum(-m.unexplained, 0)
    leave[:-1] += m.up
    leave[1:] += m.down
    return m.before - leave


def fast(tables, tag, on):
    """tag [M, N, K]; on(i): is the ground tagged in this step?"""
    m = tables[0][0]
    a, b = (np.zeros(m.before.shape + tag.shape[-1:], "f4") for _ in range(2))
    total = np.zeros(tag.shape, "f4")
    for i, (t, stay) in enumerate(tables):
        ground = t.from_ground.astype("f4") * on(i)
        advance(a, tag, t.before, stay, t.east, t.south, t.up, t.down, ground, t.to_ground, total, b)
        a, b = b, a
    return total


if __name__ == "__main__":
    moves, area, _ = all_moves(stored(), lambda net: 3 * abs(net), 600)
    n = len(moves)
    back = [(r, stays(r)) for r in (m.reversed() for m in moves[::-1])]
    back = [(type(r)(**{k: (v.astype("f4") if k != "periodic" else v) for k, v in vars(r).items()}), s.astype("f4")) for r, s in back]
    on = lambda i: i < n - 72  # noqa: E731  12 to 23 h
    from prove_region import rhine

    slow = follow(moves, lambda i: rhine * (i >= 72), backward=True)["to ground"]
    base = None
    for K in (1, 16, 429, 1681):
        tag = np.repeat(rhine[..., None], K, -1).astype("f4")
        fast(back, tag, on)
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            out = fast(back, tag, on)
            times.append(time.perf_counter() - t0)
        base = base or min(times)
        print(f"{K} tags: {min(times):.3f} s, {min(times) / base:.1f} x one tag; differs from numpy {abs(out[..., 0] - slow).max() / slow.max():.1e}")
