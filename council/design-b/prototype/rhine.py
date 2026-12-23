"""The small Rhine case: compare with base, check the ledger, time it."""
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import xarray as xr
from follow import Weather, follow, ledgers, shares
from ledger import MOVES, arrive

BASE = Path.home() / "wam2layers/council/base/tests/test_data"
rhine = xr.open_dataset(BASE / "region_rhine.nc").tagging_region.values.reshape(-1, 1).astype(float)
w = Weather(BASE / "verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc")
event = lambda i: rhine if i is None or i >= 12 else None

def track(tag, backward, mixing=3, longest=600, unexplained="own"):
    return follow(shares(ledgers(w, 0, 23, longest, mixing, backward), backward, unexplained), tag, shape=(41, 41))

def clock(f):
    best, r = 9e9, None
    for _ in range(3):
        t = perf_counter(); r = f(); best = min(best, perf_counter() - t)
    return r, best

# 1. Every ledger adds up, nothing is negative
worst, low, count, unexplained, total = 0, 0, 0, 0, 0
for _, L in ledgers(w, 0, 23):
    out = sum(L.moves.values()) + L.rain + L.vanished
    inn = sum(arrive(k, MOVES[n]) for n, k in L.moves.items()) + L.evaporation + L.appeared
    q = (slice(None), slice(1, -1), slice(1, -1))
    worst = max(worst, abs(out / L.water0 - 1)[q].max(), abs(inn / L.water1 - 1)[q].max())
    low = min(low, *(k[q].min() for k in (*L.moves.values(), L.rain, L.evaporation, L.appeared, L.vanished)))
    count += 1; unexplained += (L.appeared + L.vanished)[q].sum(); total += L.rain[q].sum()
print(f"steps {count}; worst column sum error {worst:.1e}; lowest number {low:.1e}")

# 2. The Rhine, backward
def show(name, r):
    t = r["tagged"].sum()
    print(f"{name:32}", {k: f"{r[k].sum() / t:.2%}" for k in ("ground", "edge", "air", "unexplained")},
          f"sum-1 = {sum(r[k].sum() for k in ('ground', 'edge', 'air', 'unexplained')) / t - 1:.1e}", f"tagged {t:.6e}")
back = track(event, True); show("backward", back)
spread = track(event, True, unexplained="spread"); show("backward, unexplained spread", spread)
show("backward, 200 s", track(event, True, longest=200)); show("backward, mixing 0", track(event, True, mixing=0))
if len(sys.argv) > 1:  # the output of base, for the same period
    b = xr.open_mfdataset(sorted(Path(sys.argv[1]).glob("backtrack*.nc"))).load()
    kg = {n: b[n].sum("time").values * w.area for n in ("e_track", "tagged_precip", "losses", "gains")}
    print("base: found", f"{kg['e_track'].sum() / kg['tagged_precip'].sum():.2%}", "left", f"{kg['losses'].sum() / kg['tagged_precip'].sum():.2%}", "tagged", f"{kg['tagged_precip'].sum():.6e}")
    for name, r in (("own", back), ("spread", spread)):
        e = r["ground"].reshape(41, 41)
        print(f"  misplaced against base ({name}): {abs(e - kg['e_track']).sum() / kg['e_track'].sum() / 2:.2%}, total {e.sum() / kg['e_track'].sum() - 1:+.2%}")

# 3. Every pixel its own tracer, forward; summed over the Rhine it must equal backward
pixels = np.eye(41 * 41)
steps = list(ledgers(w, 0, 23))
forward = shares(steps, False)
table = follow(forward, lambda i: pixels, shape=(41, 41))["ground"]
table -= follow([s for s in forward if s[0] < 12], lambda i: pixels, shape=(41, 41))["ground"]  # rain during the event
there = (table * rhine).sum(axis=0).reshape(41, 41)
inner = np.s_[1:-1, 1:-1]
here = back["ground"].reshape(41, 41)
print(f"forward against backward: total {there[inner].sum() / here[inner].sum() - 1:.1e}, per pixel {abs(there - here)[inner].max() / here.max():.1e}")
other = track(event, True, mixing=0)["ground"].reshape(41, 41)
print(f"  with mixing 0 in one of them: {abs(there - other)[inner].max() / here.max():.1e}")

# 4. Time
_, t = clock(lambda: list(ledgers(w, 0, 23))); print(f"make {len(steps)} ledgers {t:.3f} s")
_, t = clock(lambda: shares(steps, False)); print(f"divide them {t:.3f} s")
back_steps = shares(ledgers(w, 0, 23, backward=True), True)
for n in (1, 16):
    m = np.repeat(rhine, n, 1); _, t = clock(lambda: follow(back_steps, lambda i: m if i is None or i >= 12 else None, shape=(41, 41))); print(f"{n} region(s): {t:.3f} s")
for dtype in (np.float64, np.float32):
    f, p = shares(steps, False, dtype=dtype), pixels.astype(dtype)
    for block in (1681, 256, 64, 32):
        _, t = clock(lambda: follow(f, lambda i: p, block, shape=(41, 41))); print(f"1681 tracers forward {dtype.__name__} blocks of {block}: {t:.2f} s", flush=True)
