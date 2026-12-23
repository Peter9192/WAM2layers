"""Where did the rain on the Rhine come from? See it move, and check what you see."""
import numpy as np

import wam2layers as wam
from wam2layers.wings import film as cinema  # wing

DATA = "tests/test_data/"

# Scene 1: small enough for paper. Nine cells in a row, 8 kg/m2 of water in each, and a
# steady wind that carries a quarter of each cell to its neighbour in one step.
quarter = 111194.93 / 3600 / 4  # m/s, on the equator, for cells of one degree and steps of an hour
toy = wam.made_up(hours=2, longitude=np.arange(9.0), water=8, east=quarter)
second = toy.water.isel(time=0) * (toy.longitude == 2)  # kg/m2: all water of the third cell
paper = wam.track(toy, air=second, longest_step=3600)
np.testing.assert_allclose(paper.in_air.values.squeeze()[2:6], [4.5, 3, 0.5, 0], atol=1e-3)

# Scene 2: the same function, with real weather. A film keeps every step.
forcing = wam.open_forcing(DATA + "verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc")
rain = wam.region(DATA + "region_rhine.nc", forcing) * wam.during(forcing, "2022-08-31T12")
flow = wam.Flow(forcing, mixing=3, keep=True)
film = cinema.record(flow, rain=rain)

# Every change in the picture has a name, an equation and a reason. Nothing else changes.
for name, (equation, words) in wam.PROCESSES.items():
    print(f"{name:17} {equation:36} {words}")
print(film.at("15:00").cell(latitude=50, longitude=6).explain())  # the bookkeeping of one cell, with the lines of code

assert set(film.processes) == set(wam.PROCESSES)
assert (film.after[:-1] == film.before[1:]).all()  # nothing happens between two frames
gap = film.after - film.before - sum(film.change(name) for name in film.processes)
assert abs(gap).max() < 1e-9 * film.after.max(), "water moved, but no process says why"
for name in film.processes:  # hide one, any one: we must notice
    assert abs(gap + film.change(name)).max() > 1e-6 * film.after.max(), f"the check doesn't see {name}"

# Scene 3: the same story, told by drops. Each drop moves or stays, with the chances that the film shows. Where water
# vanished from the data, a drop gets heavier: the page draws it larger.
few, many = film.drops(10_000, seed=1), film.drops(100_000, seed=1)
error = [wam.misplaced(drops.found, film.found) for drops in (few, many)]
print(f"misplaced: {error[0]:.0%} with 10 000 drops, {error[1]:.0%} with 100 000")
assert error[1] < 0.15
assert 2.5 < error[0] / error[1] < 4  # ten times more drops: sqrt(10) = 3.2 better

# Scene 4: one page. Play, stop inside a step, click a cell, follow a drop, and switch
# the mixing between three runs. The page has no physics: it shows what Python did.
runs = {f"mixing {k}": cinema.record(wam.Flow(forcing, mixing=k, keep=True), rain=rain) for k in (0, 3, 10)}
page = cinema.page(runs, drops=many.sample(300), save="rhine.html")
shown = page.read_back()["mixing 3"]  # from the file, not from memory
np.testing.assert_allclose(shown.after, film.after, atol=page.rounding)
assert page.rounding < 0.01 * film.after.max()
assert page.size < 10e6 and not page.links_to_load  # one file, works without internet
