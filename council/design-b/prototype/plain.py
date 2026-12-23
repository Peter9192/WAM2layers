"""One step for n tracers: scipy's sparse product against plain numpy. Same numbers?"""
from pathlib import Path
from time import perf_counter
import numpy as np
from follow import Weather, ledgers, shares
w = Weather(Path.home() / "wam2layers/council/base/tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc")
s = shares(ledgers(w, 0, 1), False)[0][1].move
data, source = s.data.reshape(-1, 7), s.indices.reshape(-1, 7)
def plain(tag):
    out = data[:, :1] * tag  # what stays
    for k in range(1, 7):
        out += data[:, k : k + 1] * tag[source[:, k]]
    return out
for n in (1, 16, 64):
    tag, times = np.random.default_rng(0).random((3362, n)), []
    for f in (plain, lambda t: s @ t):
        best = 9e9
        for _ in range(50):
            t = perf_counter(); r = f(tag); best = min(best, perf_counter() - t)
        times.append(best * 1e6)
    print(n, "tracers: numpy %.0f, scipy %.0f microseconds" % tuple(times), "difference", abs(plain(tag) - s @ tag).max())
