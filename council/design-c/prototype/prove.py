"""Run the core on the small Rhine case: compare with base, and try to break it."""

import time

import numpy as np
import xarray as xr
from moves import changes, follow, make_moves
from weather import DATA, all_moves, raw, stored

kvf = lambda k: lambda net: k * abs(net)  # noqa: E731
rhine = np.nan_to_num(xr.open_dataarray(DATA / "region_rhine.nc").values)


def after_noon(n):  # steps between 12 and 23 h
    return lambda i: rhine * (i >= 12 * n)


def budget(out):
    total = out["tagged"].sum()
    return {k: round(float(v.sum() / total), 4) for k, v in out.items() if k != "tagged"}


def misplaced(a, b):
    return abs(a / a.sum() - b / b.sum()).sum() / 2


w = stored()
print("1. held back by step:")
for step in (600, 300, 150):
    m, area, held = all_moves(w, kvf(3), step)
    out = follow(m, after_noon(3600 // step), backward=True)
    print(step, f"held back {held:.2%}", budget(out))

moves, area, _ = all_moves(w, kvf(3), 300)
n = 12
t = time.perf_counter()
back = follow(moves, after_noon(n), backward=True)
print(f"2. one tag, {len(moves)} steps: {time.perf_counter() - t:.3f} s")
print("   budget - 1:", sum(v.sum() for k, v in back.items() if k != "tagged") / back["tagged"].sum() - 1)
gap = max(abs(m.before + (m.east[..., :-1] - m.east[..., 1:]) + (m.south[..., :-1, :] - m.south[..., 1:, :])
          + m.from_ground - m.to_ground + m.unexplained
          + np.concatenate([m.down - m.up, 0 * m.up[:1]]) - np.concatenate([0 * m.up[:1], m.down - m.up])
          - m.after).max() / m.after.max() for m in moves)  # fmt: skip
print("   water budget of the moves:", gap, " smallest tagged/water:", back["in air"].min() / area.max())

box = np.zeros_like(rhine)
box[:20, 20:] = 1
from_box = (back["to ground"] * box).sum()
there = []


def rain_in(moves, tag_ground, target, **options):  # forward, counting only rain on the target
    tagged, total = np.zeros_like(moves[0].before), 0
    for i, m in enumerate(moves):
        change, _ = changes(tagged, m, **options)
        total -= (change["to ground"].sum(-3) * target(i)).sum()
        tagged = tagged + sum(change.values()) + tag_ground * m.from_ground
    return total


print("3. box to Rhine, forward/backward - 1:", rain_in(moves, box, after_noon(n)) / from_box - 1)

wrong = [m.reversed().reversed() for m in moves]
for m in wrong:
    m.east = -m.east
print("   with the east wind turned in one direction:", rain_in(wrong, box, after_noon(n)) / from_box - 1)

t = time.perf_counter()
rows = np.eye(41)[:, :, None] * np.ones(41)
sixteen = np.repeat(rhine[None], 16, 0)
follow(moves, lambda i: sixteen * (i >= 12 * n), backward=True)
print(f"4. sixteen tags: {time.perf_counter() - t:.3f} s")


print("5. unexplained water like its surroundings")
like = dict(unexplained="like its surroundings")
mixed = follow(moves, after_noon(n), backward=True, **like)
print("  ", budget(mixed), "forward/backward - 1:", rain_in(moves, box, after_noon(n), **like) / (mixed["to ground"] * box).sum() - 1)
print("   source pattern differs from 'apart':", misplaced(back["to ground"], mixed["to ground"]))

print("6. compare with base")
from wam2layers import forcing, track  # noqa: E402
from wam2layers.config import Config  # noqa: E402
from wam2layers.track.simulation import Simulation  # noqa: E402
import os, tempfile, yaml  # noqa: E402, E401

os.chdir(DATA.parent.parent)
settings = yaml.safe_load(open(DATA / "config_rhine.yaml"))
settings |= {"output_data": tempfile.mkdtemp(), "output_frequency": "24h", "timestep": 300}
settings["forcing_data"] = {"store": str(DATA / "verify_output/preprocessed_data")}
sim = Simulation(forcing.from_config(Config(**settings)), Config(**settings))
while not sim.finished:
    sim.step()
o = sim.output
base = o.e_track.values * area
total = float((o.tagged_precip.values * area).sum())
print("   base: found", base.sum() / total, "in air", float((o.s_track_restart.values * area).sum() / total),
      "losses", float((o.losses.values * area).sum() / total), "gains", float((o.gains.values * area).sum() / total))
same_rain, _, _ = all_moves(w, kvf(3), 300, rain_time="interpolate")
inside = np.pad(np.ones((39, 39)), 1)
for name, options in (("apart", {}), ("surroundings", like)):
    mine = follow(same_rain, after_noon(n), backward=True, **options)
    a = mine["to ground"]
    print("  ", name, budget(mine), "tagged/base", mine["tagged"].sum() / total, "misplaced", misplaced(a * inside, base * inside),
          "correlation", np.corrcoef((a * inside).ravel(), (base * inside).ravel())[0, 1])

print("7. raw ERA5, other methods")
for name, edges, mixing in (("1", [1, 0], kvf(0)), ("2 kvf 0", [1, 0.75, 0], kvf(0)), ("2 kvf 3", [1, 0.75, 0], kvf(3)),
                            ("2 kvf 10", [1, 0.75, 0], kvf(10)), ("2 complete", [1, 0.75, 0], lambda net: np.inf * np.ones_like(net)),
                            ("8 kvf 3", np.linspace(1, 0, 9), kvf(3))):  # fmt: skip
    t = time.perf_counter()
    m, area, held = all_moves(raw(edges), mixing, 300)
    out = follow(m, after_noon(n), backward=True)
    f = rain_in(m, box, after_noon(n)) / (out["to ground"] * box).sum() - 1
    print(f"   {name:10} {time.perf_counter() - t:.1f} s, held back {held:.2%}, {budget(out)}, both ways {f:.1e}")

print("8. known answers")
# nine cells in a row, 8 kg each, a quarter moves on
row = np.full((1, 1, 9), 8.0)
toy, _ = make_moves(row, row, np.full((1, 1, 10), 2.0), np.zeros((1, 2, 9)), np.zeros((1, 9)), np.zeros((1, 9)), kvf(3))
start = np.zeros((1, 1, 9))
start[..., 2] = 8
print("   toy:", follow([toy, toy], lambda i: np.zeros((1, 9)), start)["in air"][0, 0, :6])
# steady wind from the coast, rain = evaporation: 1 - exp(-E x / F); per metre of width, cells of 100 km
E, W, u, dx, dt = 4 / 86400, 25.0, 10.0, 100e3, 3600
x = (np.arange(30) + 0.5) * dx
steady, _ = make_moves(np.full((1, 1, 30), W * dx), np.full((1, 1, 30), W * dx), np.full((1, 1, 31), W * u * dt),
                       np.zeros((1, 2, 30)), np.full((1, 30), E * dx * dt), np.full((1, 30), E * dx * dt), kvf(3))  # fmt: skip
share = follow([steady] * 480, lambda i: np.ones((1, 30)))["in air"] / (W * dx)
print("   theory:", abs(share[0, 0] - (1 - np.exp(-E * x / W / u))).max())
