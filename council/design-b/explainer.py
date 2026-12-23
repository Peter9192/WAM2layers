"""Where did the rain on the Rhine come from? See it move, and check what you see."""

import webbrowser

import numpy as np
import xarray as xr
import wam2layers as wam
from wam_wings import page as pages

DATA = "tests/test_data/"

# Scene 1: small enough for paper. Nine cells in a row, 8 kg/m2 of water in each, and a
# steady wind that carries a quarter of each cell to its neighbour in one step.
toy = wam.toy_air(cells=9, water=8, moves=1 / 4, steps=2)
paper = wam.track(toy, evaporation=None, start=toy.water.where(toy.cell == 2, 0))
np.testing.assert_allclose(paper.air.squeeze()[2:6], [4.5, 3, 0.5, 0], atol=1e-12)

# Scene 2: the same function, with real weather. A film keeps every step.
air = wam.open_air(
    DATA + "verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
)
rhine = xr.open_dataarray(DATA + "region_rhine.nc").fillna(0) * (air.time.dt.hour >= 12)
film = wam.prepare(air, longest_step="10min").film(rain=rhine)  # rain is followed backward

# Every change in the picture has a name, an equation and a reason. Nothing else changes.
for process in film.processes:  # wind, rain, evaporation, exchange, unexplained, mixing, edge
    print(f"{process.name:12} {process.equation:32} {process.words}")
print(film.at("15:00").cell(lat=50, lon=6).explain())  # the bookkeeping of one cell

changes = {p.name: film.change(p.name) for p in film.processes}
assert (film.after[:-1] == film.before[1:]).all()  # nothing happens between two frames
gap = film.after - film.before - sum(changes.values())
assert abs(gap).max() < 1e-9, "water moved, but no process says why"
for name in changes:  # hide one, any one: we must notice
    assert abs(gap + changes[name]).max() > 1e-6, f"the check doesn't see {name}"

# Scene 3: the same story, told by drops. Each drop either moves or stays, with the
# chances that the film shows. One drop is a path; many drops together are the map.
few, many = film.drops(10_000, seed=1), film.drops(100_000, seed=1)
error = [wam.misplaced(drops.sources, film.sources) for drops in (few, many)]
print(f"misplaced: {error[0]:.0%} with 10 000 drops, {error[1]:.0%} with 100 000")
assert error[1] < 0.15
assert 2.5 < error[0] / error[1] < 4  # ten times more drops: sqrt(10) = 3.2 better

# Scene 4: one page. Play, stop inside a step, click a cell, follow a drop, and switch
# the mixing between three runs. The page has no physics: it shows what Python did.
runs = {f"mixing {k}": film.again(mixing=k) for k in (0, 3, 10)}
page = pages.play(runs, drops=many.sample(300), save="rhine.html")
shown = page.read_back()["mixing 3"]  # from the file, not from memory
np.testing.assert_allclose(shown.after, film.after, atol=page.rounding)
assert page.rounding < 0.01 * film.after.max()
assert page.size < 10e6 and not page.links_to_load  # one file, works without internet
webbrowser.open(page.url)
