"""Rain golf: pour coloured water into the air, and make it rain on the Eifel.

A headless round of the game, on one small day of ERA5. Run it from the root of the repository.
Every rule of the game is also a test of the model.
"""
import time
from pathlib import Path

import wam2layers as wam
from wam2layers.play import World, box  # wing

DAY = "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
HOLE = box(west=6, south=49, east=8, north=51)
NEAR = box(west=5, south=48, east=9, north=52)  # no shots from here
start = time.perf_counter()
world = World(wam.open_weather(DAY, wam.recipes.version3))  # one day of weather, in memory; time stands at the start

# The caddy runs the film backwards: how likely does water at each spot rain into the hole?
chance = world.chance(HOLE).outside(NEAR)  # layer, latitude, longitude; 0 to 1
tee = chance.best()  # a spot: layer, latitude, longitude
par = chance.at(tee)
print(f"Tee at {tee}, par {par:.1%}")
bookmark = None

# Three balls at once, each its own colour. Most people expect the wind from the west.
balls = {"caddy": tee, "west low": tee.at(lon=4.75, layer=0), "west high": tee.at(lon=4.75, layer=1)}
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

# What if? Rewind to 3 o'clock, and turn off the rain. The other future stays intact.
drought = bookmark.fork()
drought.weather.rain[:] = 0
drought.play()

# Rewind and play on without touching anything: must be the same future, bit for bit.
replay = bookmark.fork()
replay.play()

page = world.share("rain-golf.html", hole=HOLE)  # the round as one page, playable without Python
print({k: f"{v:.1%}" for k, v in score.items()}, f"in {time.perf_counter() - start:.1f} s")

# Backward predicts forward. With the wrong sign of the wind in one direction, this fails.
assert abs(score["caddy"] - par) < 0.25 * par, "the caddy lies"
assert max(score["west low"], score["west high"]) < score["caddy"] / 2, "wrong wind"
for colour in balls:  # no water from nowhere, also for each colour apart
    where = world.balance(colour)  # rained, in the air, blown out, unexplained; parts of what was poured
    assert abs(where.rained + where.air + where.out + where.unexplained - 1) < 1e-3, f"{colour} leaks"
assert drought.rained(HOLE, "caddy") < score["caddy"] / 10, "changing the weather did nothing"
assert (replay.look().colours["caddy"] == film).all(), "a rewind changes the future"
assert time.perf_counter() - start < 10, "too slow to be fun"
html = Path(page).read_text()
assert len(html) < 5e6 and "src=\"http" not in html, "can't mail this to a friend"
