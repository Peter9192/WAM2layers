"""Eiffel, two weeks: time, split steps, and the budget. Run through heavy.sh."""
import resource, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import xarray as xr
from follow import Weather, follow, ledgers
from ledger import make_shares
R = Path.home() / "wam2layers/council/_shared/reference-eiffel"
region = xr.open_dataarray(next(R.glob("region*.nc"))).values.reshape(-1, 1).astype(float)
clock = Counter()
class Cached(Weather):  # one day at a time in memory
    day = None
    def fields(self, i):
        return super().fields(i)
files = sorted((R / "preprocessed_data").glob("*.nc"))
t0 = time.perf_counter()
ds = xr.concat([xr.open_dataset(f).load() for f in files], "time")
w = Weather(ds); print("read", round(time.perf_counter() - t0, 1), "s", ds.sizes)
n = len(ds.time) - 1; begin = n - 48
for longest, unexplained in ((480, "spread"), (480, "own")):
    count, capped = Counter(), [0.0, 0.0]
    def steps():
        for i, L in ledgers(w, 0, n, longest, 3, True):
            count[i] += 1
            yield i, make_shares(L, True, unexplained)
    t0 = time.perf_counter()
    r = follow(steps(), lambda i: region if i is None or i >= begin else None, shape=(ds.sizes["latitude"], ds.sizes["longitude"]))
    t = time.perf_counter() - t0
    tagged = r["tagged"].sum()
    print(unexplained, f"{t:.1f} s for {sum(count.values())} steps; steps per hour:", sorted(Counter(count.values()).items()),
          {k: f"{r[k].sum() / tagged:.2%}" for k in ("ground", "edge", "air", "unexplained")}, flush=True)
print("memory", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, "MB")
