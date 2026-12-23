"""Random weather far beyond ERA5: do the moves still close, and does no cell give more than it has?"""
import numpy as np
from moves import follow, make_moves, outflow

rng, held = np.random.default_rng(1), []
for case in range(300):
    L, periodic = rng.integers(1, 9), bool(rng.integers(2))
    shape = (L, 8, 10)
    size = 10 ** rng.uniform(-2, 1)
    states = [10 ** rng.uniform(-3, 1, shape) for _ in range(4)]
    moves = []
    for a, b in zip(states, states[1:]):
        x, y = rng.normal(0, size, (L, 8, 11)), rng.normal(0, size, (L, 9, 10))
        if periodic:
            x[..., -1] = x[..., 0]
        rain, evap = (rng.uniform(0, 0.4, shape[1:]) * w for w in (np.minimum(a, b).sum(0), b[0]))
        m, h = make_moves(a, b, x, y, rain, evap, lambda net: 3 * abs(net), periodic)
        held.append(h / (abs(x).sum() + abs(y).sum()))
        out = outflow(m.east, m.south) + m.to_ground + np.maximum(-m.unexplained, 0)
        out[:-1] += m.up
        out[1:] += m.down
        assert (out <= m.before * (1 + 1e-9)).all()
        moves.append(m)
    for backward in (False, True):
        r = follow(moves, lambda i: np.ones(shape[1:]), backward=backward)
        assert r["in air"].min() > -1e-12
        total = sum(v.sum() for k, v in r.items() if k != "tagged")
        assert abs(total / r["tagged"].sum() - 1) < 1e-12
        # all tagged both ways: evaporation that became rain is the same water
        if backward:
            assert abs(r["to ground"].sum() / forward - 1) < 1e-10
        forward = r["to ground"].sum()
print(f"300 random cases pass; held back {min(held):.0%} to {max(held):.0%} of the wind")
