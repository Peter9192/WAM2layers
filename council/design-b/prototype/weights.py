"""Eiffel: how much heavier do drops become backward in time, and how much is held back?"""
import sys
from time import perf_counter
import numpy as np
import xarray as xr
from book import SIDES, make_book
from film import COUNCIL, INNER, books, rhine
from follow import Weather
from ledger import make_ledger

# The limit in action: steps of an hour, against ledger.py
w, _, _ = rhine()
for seconds in (3600, 10800):
    air = w.step(15, 0, 1)
    a, b = make_ledger(air, seconds), make_book(air, seconds)
    worst = max(abs(x - y).max() / a.water0.max() for x, y in [(a.moves[s], b.moves(s)) for s in SIDES] + [(a.vanished, b.entries["unexplained"]["out"]), (a.moves["stay"], b.stay())])
    print(f"step of {seconds} s: against ledger.py {worst:.1e}; held back in {(b.held_back['too much for the cell'][INNER] > 1e-9 * a.water0.max()).mean():.2%} of the cells")

R = COUNCIL / "_shared/reference-eiffel"
days = int(sys.argv[1])
files = sorted((R / "preprocessed_data").glob("*.nc"))[-days:]
w = Weather(xr.concat([xr.open_dataset(f).load() for f in files], "time"))
region = xr.open_dataarray(next(R.glob("region*.nc"))).values.astype(float)
n = len(w.ds.time) - 1
r, t, rain, held, steps = np.random.default_rng(1), perf_counter(), 0, {}, 0
from ledger import MOVES, arrive
at, weight, last = np.zeros((3, 0), int), np.zeros(0), None
for i, b in books(w, 0, n, 480):
    steps += 1
    rain += b.entries["rain"]["out"][INNER].sum()
    for k, v in b.held_back.items():
        held[k] = held.get(k, 0) + v[INNER].sum()
    if weight.size:
        kg = [b.entries["evaporation"]["in"], b.entries["unexplained"]["in"], *(arrive(b.moves(s), MOVES[s]) for s in SIDES)]
        way = (r.random(weight.size) * b.after[tuple(at)] > np.cumsum([k[tuple(at)] for k in kg], axis=0)).sum(axis=0)
        for j, side in enumerate(SIDES):
            at[:, way == j + 2] -= np.array(MOVES[side])[:, None]
        at, weight = at[:, way > 1], weight[way > 1]
    if i == n - 1 and not weight.size:  # all drops start in the last hour, in proportion to the rain there
        new = b.entries["rain"]["out"] * region
        at = np.array(np.unravel_index(r.choice(new.size, 50_000, p=(new / new.sum()).ravel()), new.shape)); weight = np.ones(50_000)
    keep = (at[1] > 0) & (at[2] > 0) & (at[1] < b.before.shape[1] - 1) & (at[2] < b.before.shape[2] - 1)
    at, weight = at[:, keep], weight[keep]
    weight *= (b.before / (b.before - b.entries["unexplained"]["out"]))[tuple(at)]
    if i % 24 == 0 and i != last and weight.size:
        last = i
        print(f"{(n - i) / 24:.0f} days back, {perf_counter() - t:.0f} s: {weight.size} drops left; weight median {np.median(weight):.2f}, 99% {np.quantile(weight, .99):.2f}, max {weight.max():.1f}", flush=True)
print(f"{steps} steps; held back, as part of all rain:", {k: f"{v / rain:.2%}" for k, v in held.items()})
