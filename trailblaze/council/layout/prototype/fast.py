"""The performance geek's wing in short: `forward` and `backward` of moves.py, in numba. The physics stays there."""
import numba as nb
import numpy as np


@nb.njit(parallel=True, fastmath=True, cache=True)
def _step(share, tag, m, axes, on, back, new, scale, found, over, tagged):
    """m: stays, leaves to the ground, leaves over the edge, enters from the ground; each [L, M, N]."""
    L, M, N, T = share.shape
    for row in nb.prange(M):
        j = np.int64(row)  # signed, so that j - 1 works
        for l in range(L):
            for i in range(N):
                here, out = share[l, j, i], new[l, j, i]
                stay, ground, edge, enter = m[0, l, j, i], m[1, l, j, i], m[2, l, j, i], m[3, l, j, i]
                for t in range(T):
                    out[t] = stay * here[t] + enter * tag[j, i, t]
                    found[j, i, t] += ground * here[t]
                    over[j, i, t] += edge * here[t]
                    tagged[j, i, t] += enter * tag[j, i, t]
                for p in range(len(axes)):
                    for way in (1, -1):
                        ll = (l + way) % L if axes[p] == 0 else l
                        jj = (j + way) % M if axes[p] == 1 else j
                        ii = (i + way) % N if axes[p] == 2 else i
                        kg = back[p, l, j, i] if way == 1 else on[p, ll, jj, ii]
                        if kg > 0:
                            other = share[ll, jj, ii]
                            for t in range(T):
                                out[t] += kg * other[t]
                for t in range(T):
                    out[t] *= scale[l, j, i]


@nb.njit(parallel=True, fastmath=True, cache=True)
def _book(book, kg, share):
    L, M, N, T = share.shape
    for j in nb.prange(M):
        for l in range(L):
            for i in range(N):
                if kg[l, j, i] > 0:
                    for t in range(T):
                        book[j, i, t] += kg[l, j, i] * share[l, j, i, t]


def _arrays(moves):
    if not hasattr(moves, "fast"):  # kept with the moves, so made once per step
        axes, on, back = zip(*moves.between.values())
        out = moves.rain + moves.edge_out + moves.vanished + sum(o + np.roll(b, 1, a) for a, o, b in moves.between.values())
        gives = moves.before - moves.vanished
        per_kg = np.divide(1, gives, out=np.zeros_like(gives), where=gives > 0)
        moves.fast = (np.stack([moves.before - out, moves.rain, moves.edge_out, moves.evaporation]), np.array(axes), np.stack(on), np.stack(back), per_kg)
    return moves.fast


def forward(moves, kg, tag, books):
    m, axes, on, back, per_kg = _arrays(moves)
    new = np.empty_like(kg)
    _step(kg * per_kg[..., None], tag, m, axes, on, back, new, np.ones_like(per_kg), books["found"], books["edge"], books["tagged"])
    return new


def backward(moves, chance, tag, books):
    m, axes, on, back, _ = _arrays(moves.reverse)
    new = np.empty_like(chance)
    _step(chance, tag, m, axes, on, back, new, _arrays(moves)[-1], books["found"], books["edge"], books["tagged"])
    _book(books["appeared"], moves.appeared, chance)
    _book(books["vanished"], moves.vanished, new)
    return new
