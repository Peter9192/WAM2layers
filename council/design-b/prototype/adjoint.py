"""Backward as the transpose of forward, with one matrix for both.

Forward: water that vanishes from the data takes no tag along, and water that appears has no
tag. chance[cell] is then the chance that a tagged kg in that cell becomes the rain we ask about.
Backward finds that chance, from the last step to the first. The kg that a place gave to the
rain is what it put into a cell, times the chance of that cell. Water that appears gives, water
that vanishes takes back: `unexplained` is the difference.
"""
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import xarray as xr
from follow import Weather, follow, ledgers
from ledger import make_shares

HERE = Path.home() / "wam2layers/council"


def backward(steps, tag, shape):
    """steps: (input interval, ledger), last one first. tag(i): [column, tracer], 0 to 1, or None."""
    chance, out = None, None
    ring = np.ones(shape, bool)
    ring[1:-1, 1:-1] = False
    for i, ledger in steps:
        divide_by = ledger.water0  # forward and backward: the water before the step
        s = make_shares(ledger._replace(water0=divide_by), False, "spread")
        if chance is None:
            layers, n = len(ledger.water0), tag(None).shape[1]
            outer = np.tile(ring.reshape(-1), layers)
            chance = np.zeros((s.move.shape[0], n))
            out = {k: np.zeros((ring.size, n)) for k in ("evaporation", "edge", "unexplained", "tagged")}
        add = lambda kg: (kg.reshape(-1, 1) if kg.ndim > 1 else kg)
        column = lambda x: x.reshape(layers, ring.size, n).sum(axis=0)
        out["evaporation"] += column(ledger.evaporation.reshape(-1, 1) * chance)
        out["unexplained"] += column(ledger.appeared.reshape(-1, 1) * chance)
        chance = s.move.T @ chance
        part = tag(i)
        inside = ~outer[:, None]
        if part is not None:
            chance += (s.ground.T @ part) * inside
            out["tagged"] += column(ledger.rain.reshape(-1, 1) * inside * np.tile(part, (layers, 1)))
        out["unexplained"] -= column(ledger.vanished.reshape(-1, 1) * inside * chance)
        moved = (ledger.water0 - ledger.vanished).reshape(-1, 1) * chance
        out["edge"] += column(moved * ~inside)
        chance[outer] = 0
        water = ledger.water0
    return out | {"air": water.reshape(-1, 1) * chance}


def show(name, r):
    t = r["tagged"].sum()
    places = {k: r[k].sum() / t for k in ("evaporation", "edge", "air", "unexplained")}
    print(name, {k: f"{v:.2%}" for k, v in places.items()}, f"sum-1 = {sum(places.values()) - 1:.1e}", flush=True)


def main():
    if len(sys.argv) == 1:
        data = HERE / "base/tests/test_data"
        w = Weather(data / "verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc")
        rhine = xr.open_dataset(data / "region_rhine.nc").tagging_region.values.reshape(-1, 1).astype(float)
        event = lambda i: rhine if i is None or i >= 12 else None
        results = {}
        for longest, mixing in ((600, 3), (300, 3), (100, 3), (600, 0)):
            results[longest, mixing] = backward(ledgers(w, 0, 23, longest, mixing, True), event, (41, 41))
            show(f"Rhine, {longest} s, mixing {mixing}", results[longest, mixing])
        here = results[600, 3]["evaporation"][:, 0]
        pixels = np.eye(1681)
        steps = [(i, make_shares(ledger, False, "spread")) for i, ledger in ledgers(w, 0, 23)]
        whole = follow(steps, lambda i: pixels, shape=(41, 41))
        early = follow([s for s in steps if s[0] < 12], lambda i: pixels, shape=(41, 41))["ground"]
        there = ((whole["ground"] - early) * rhine).sum(axis=0)
        inner = np.zeros((41, 41), bool); inner[1:-1, 1:-1] = True; inner = inner.reshape(-1)
        print(f"forward from every pixel against backward: {abs(there - here)[inner].max() / here.max():.1e} of the maximum")
        print(f"  with mixing 0 in one of them: {abs(there - results[600, 0]['evaporation'][:, 0])[inner].max() / here.max():.1e}")
        kg = sum(whole[k].sum(axis=0) for k in ("ground", "edge", "air"))
        print(f"forward budget: worst pixel {abs(kg / whole['tagged'].sum(axis=0) - 1)[inner].max():.1e}")
    else:
        R = HERE / "_shared/reference-eiffel"
        ds = xr.concat([xr.open_dataset(f).load() for f in sorted((R / "preprocessed_data").glob("*.nc"))], "time")
        w = Weather(ds)
        region = xr.open_dataarray(next(R.glob("region*.nc"))).values.reshape(-1, 1).astype(float)
        n, shape = len(ds.time) - 1, (ds.sizes["latitude"], ds.sizes["longitude"])
        for longest in (480, 240):
            t, count = perf_counter(), Counter()
            def steps():
                for i, L in ledgers(w, 0, n, longest, 3, True):
                    count[i] += 1
                    yield i, L
            r = backward(steps(), lambda i: region if i is None or i >= n - 48 else None, shape)
            show(f"Eiffel, {longest} s, {sum(count.values())} steps, {perf_counter() - t:.0f} s", r)


if __name__ == "__main__":
    main()
