"""The explainer's scenes on this design: does the bookkeeping close, and are drops still drops?

A film follows tagged rain backward (see adjoint.py): tagged kg = water in the cell * chance.
"""
import gzip
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import xarray as xr
from book import PROCESSES, SIDES, make_book
from follow import Weather
from ledger import MOVES, arrive, divide, leave, make_ledger

COUNCIL = Path.home() / "wam2layers/council"
INNER = np.s_[:, 1:-1, 1:-1]


def books(w, start, end, longest=600, mixing=3):
    """Backward in time: (input interval, book)."""
    for i in range(end - 1, start - 1, -1):
        n = w.parts(i, longest)
        dt = (w.seconds[i + 1] - w.seconds[i]) / n
        for p in range(n - 1, -1, -1):
            yield i, make_book(w.step(i, p / n, (p + 1) / n), dt, mixing)


def frames(books, tag):
    """Yield (before, {process: change}, after, chance) for every step, in kg of tagged water."""
    chance = None
    for i, b in books:
        if chance is None:
            chance = np.zeros_like(b.before)
        late = chance  # the chance after the step, in time; backward we start there
        new = b.entries["rain"]["out"] * tag(i)
        vanished = b.entries["unexplained"]["out"]
        moved = sum(k * leave(late, MOVES[s]) for s in SIDES for k in [b.moves(s)]) + b.stay() * late
        chance = divide(moved + new, b.before - vanished)
        change = {}
        for name, entry in b.entries.items():
            # backward: water returns to the cell that it left
            change[name] = sum(kg * leave(late, MOVES[s]) - arrive(kg, MOVES[s]) * late for s, kg in entry.items() if s in MOVES)
        change["evaporation"] = -b.entries["evaporation"]["in"] * late
        change["rain"] = new
        change["unexplained"] = vanished * chance - b.entries["unexplained"]["in"] * late
        whole = b.before * chance
        edge = whole.copy(); edge[INNER] = 0
        change["edge"] = -edge
        chance = np.where(edge > 0, 0, chance)
        yield b.after * late, change, b.before * chance, chance


def drops(books, tag, n, total, seed=1):
    """n drops backward. Returns evaporation found per cell as a part of the rain, and the weights.

    A drop goes to the cell that the water came from, with the chance that the book gives. Where
    water vanished from the data, the tag stays on less water, so the drop gets a larger weight.
    """
    r = np.random.default_rng(seed)
    at, weight = np.zeros((3, 0), int), np.zeros(0)
    found = np.zeros(1)
    for i, b in books:
        if found.size == 1:
            found, inside = np.zeros(b.before.shape), np.zeros(b.before.shape, bool)
            inside[INNER] = True
        here = tuple(at)
        # ways back: evaporation, new in the data (unexplained), the six sides; otherwise it stays
        kg = [b.entries["evaporation"]["in"], b.entries["unexplained"]["in"], *(arrive(b.moves(s), MOVES[s]) for s in SIDES)]
        pick = r.random(weight.size) * b.after[here]
        way = (pick > np.cumsum([k[here] for k in kg], axis=0)).sum(axis=0)
        np.add.at(found, tuple(at[:, way == 0]), weight[way == 0])
        for j, side in enumerate(SIDES):
            at[:, way == j + 2] -= np.array(MOVES[side])[:, None]
        keep = way > 1
        at, weight = at[:, keep], weight[keep]
        new = np.where(inside, b.entries["rain"]["out"] * tag(i), 0)
        if new.any():
            count = r.poisson(n * new.sum() / total)
            cells = r.choice(new.size, count, p=(new / new.sum()).ravel())
            at = np.hstack([at, np.array(np.unravel_index(cells, new.shape))])
            weight = np.r_[weight, np.ones(count)]
        keep = inside[tuple(at)]
        at, weight = at[:, keep], weight[keep]
        weight *= (b.before / (b.before - b.entries["unexplained"]["out"]))[tuple(at)]
    return found.sum(axis=0) / n, weight


def rhine():
    data = COUNCIL / "base/tests/test_data"
    w = Weather(data / "verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc")
    region = xr.open_dataset(data / "region_rhine.nc").tagging_region.values.astype(float)
    return w, 23, lambda i: region * (i >= 12)


def main():
    w, n, tag = rhine()
    # 1. The same ledger as make_ledger
    t = perf_counter(); kept = list(books(w, 0, n)); print(f"{len(kept)} books in {perf_counter() - t:.2f} s")
    worst = 0
    for h in (0, 7, 15, 22):
        air = w.step(h, 0, 1 / 6); a, b = make_ledger(air, 600), make_book(air, 600)
        pairs = [(a.moves[s], b.moves(s)) for s in SIDES] + [(a.moves["stay"], b.stay()), (a.appeared, b.entries["unexplained"]["in"]), (a.vanished, b.entries["unexplained"]["out"]), (a.rain, b.entries["rain"]["out"])]
        worst = max(worst, *(abs(x - y).max() / a.water0.max() for x, y in pairs))
    print(f"against ledger.py: {worst:.1e} of the water in a cell")

    # 2. What is held back without anybody seeing it?
    for name in kept[0][1].held_back:
        held = np.array([b.held_back[name][INNER] for _, b in kept])
        print(f"held back, {name}: in {np.mean(held > 1e-9 * w.area.max()):.2%} of the cells and steps, {held.sum() / sum(b.entries['rain']['out'][INNER].sum() for _, b in kept):.3f} times the rain")

    # 3. Every change has a name; hide one, and the check notices (kg/m2)
    film = list(frames(kept, tag)); area = w.area
    gap = [(after - before - sum(c.values())) / area for before, c, after, _ in film]
    print(f"largest gap {max(abs(g).max() for g in gap):.1e} kg/m2; frames join: {all((a[2] == b[0]).all() for a, b in zip(film, film[1:]))}")
    for p in film[0][1]:
        hidden = max(abs(g + c[p] / area).max() for g, (_, c, _, _) in zip(gap, film))
        print(f"  hide {p:12} gap {hidden:.1e}   {sum(c[p].sum() for _, c, _, _ in film) / sum(c['rain'].sum() for _, c, _, _ in film):+.2%} of the rain")
    print(f"most tagged water in a cell, as part of its water: {max(f[3].max() for f in film):.2f}")

    # 4. Drops
    inside_rain = sum(np.where(f[1]["rain"] + 0, f[1]["rain"], 0)[INNER].sum() for f in film)
    grid = -sum(c["evaporation"] for _, c, _, _ in film).sum(axis=0) / inside_rain
    for count in (10_000, 100_000):
        t = perf_counter(); errors = []
        for seed in (1, 2, 3):
            found, weight = drops(kept, tag, count, inside_rain, seed)
            errors.append(abs(found - grid).sum() / 2 / grid.sum())
        print(f"{count} drops: misplaced {np.round(errors, 3)}, {(perf_counter() - t) / 3:.1f} s; weights median {np.median(weight):.2f}, 99% {np.quantile(weight, .99):.2f}, max {weight.max():.2f}")

    # 5. Size of a page with every change of every process, in steps of 1/65535 of the largest
    raw = [np.array([f[2] / area, *(c / area for c in f[1].values())], "f2") for f in film]
    print(f"page data, one run: {len(gzip.compress(np.array(raw).tobytes())) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
