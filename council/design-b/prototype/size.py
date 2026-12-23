"""Where does the time go on a grid as large as Eiffel? The Rhine day, repeated 3 x 8 times."""
from pathlib import Path
from time import perf_counter
import numpy as np
from follow import Weather, ledgers
from ledger import Air, make_ledger, make_shares
w = Weather(Path.home() / "wam2layers/council/base/tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc")
air = Air(*(np.tile(a, (1,) * (a.ndim - 2) + (3, 8)) for a in w.step(12, 0, 1 / 6)))
def clock(f):
    best = 9e9
    for _ in range(15):
        t = perf_counter(); r = f(); best = min(best, perf_counter() - t)
    return r, best * 1e3
L, t = clock(lambda: make_ledger(air, 600)); print("cells", L.water0.size, f"\nmake ledger {t:.1f} ms")
s, t = clock(lambda: make_shares(L, False, "spread")); print(f"make shares {t:.1f} ms")
x = np.random.default_rng(0).random((L.water0.size, 1))
print(f"forward product {clock(lambda: s.move @ x)[1]:.2f} ms, transposed {clock(lambda: s.move.T @ x)[1]:.2f} ms")
