"""Rain golf: pour coloured water into the air, and make it rain on the Eifel.

A headless round of the game, on one small day of ERA5. Run it from the root of the repository.
Every rule of the game is also a test of the model.
"""
import time
from pathlib import Path

import wam2layers as wam
from wam2layers.wings import play  # wing

DAY = "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
forcing = wam.open_forcing(DAY)  # in memory: no file is touched after this
HOLE = wam.region([6, 49, 8, 51], forcing)
NEAR = wam.region([5, 48, 9, 52], forcing)  # no shots from here
start = time.perf_counter()
world = play.World(wam.Flow(forcing, longest_step=900, keep=True))

# The caddy runs the film backwards: how likely does water at each spot rain into the hole?
chance = world.chance(HOLE).outside(NEAR)  # layer, latitude, longitude; 0 to 1
tee = chance.best()  # a spot: layer, latitude, longitude
par = chance.at(tee)
print(f"Tee at {tee}, par {par:.1%}")
bookmark = None

# Three balls at once, each its own colour. Most people expect the wind from the west.
balls = {"caddy": tee, "west low": tee.at(longitude=4.75, layer=0), "west high": tee.at(longitude=4.75, layer=1)}
for colour, spot in balls.items():
    world.pour(spot, colour=colour, fraction=0.1)  # a tenth of the water at that spot

frames = [world.look()]
while not world.finished:
    world.step()
    frames.append(world.look())  # a cheap look at the live world, for the screen
    if world.hour == 3 and bookmark is None:
        bookmark = world.save()  # rewind to here later
score = {colour: world.rained(HOLE, colour) for colour in balls}  # part of the poured water
film = frames[-1].colours["caddy"].copy()

# What if? Rewind to 3 o'clock, and turn off the rain. The rain that doesn't fall stays in the air, for `imagine`
# changes the water too; otherwise it would only get another name. The other future stays intact.
drought = bookmark.fork(forcing=play.imagine(forcing, rain=0))
drought.play()

# Rewind and play on without touching anything: must be the same future, bit for bit.
replay = bookmark.fork()
replay.play()

page = world.share("rain-golf.html", hole=HOLE)  # the moves as whole numbers: a page that anybody can play in, offline
print({k: f"{v:.1%}" for k, v in score.items()}, f"in {time.perf_counter() - start:.1f} s")

# Backward predicts forward, exactly: both use the same moves.
assert abs(score["caddy"] - par) < 1e-6 * par, "the caddy lies"
assert max(score["west low"], score["west high"]) < score["caddy"] / 2, "wrong wind"
for colour in balls:  # no water from nowhere, also for each colour apart
    where = world.balance(colour)  # parts of what was poured
    assert abs(where.rained + where.air + where.edge - 1) < 1e-9, f"{colour} leaks"
assert drought.rained(HOLE, "caddy") < score["caddy"] / 10, "changing the weather did nothing"
assert (replay.look().colours["caddy"] == film).all(), "a rewind changes the future"
assert time.perf_counter() - start < 10, "too slow to be fun"
html = Path(page).read_text()
assert len(html) < 5e6 and 'src="http' not in html, "can't mail this to a friend"
