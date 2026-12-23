"""Rain golf: pour coloured water into the air, and make it rain on the Eifel.

A headless round of the game, on one small day of ERA5. Run it from the root of the repository.
"""
import time
from pathlib import Path

import numpy as np
import xarray as xr

import wam2layers as wam

DAY = "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
start = time.perf_counter()
weather = wam.read(DAY).load()  # one day, in memory
hole = wam.region([6, 49, 8, 51], weather)  # west, south, east, north
near = wam.region([5, 48, 9, 52], weather)  # no shots from here
world = wam.World(weather)

# The caddy reads the table backwards: the chance for all water to rain into the hole.
chance = world.chance(hole).where(near == 0, 0).assign_coords(layer=[0, 1])  # layer 0 is low
tee = chance.isel(chance.argmax(...))
par = float(tee)
print(f"Tee at {float(tee.latitude)}N {float(tee.longitude)}E, layer {int(tee.layer)}, par {par:.1%}")

# Three balls, each its own colour: a tenth of the water in one cell.
balls = {"caddy": dict(layer=int(tee.layer), longitude=float(tee.longitude)),
         "west low": dict(layer=0, longitude=4.75), "west high": dict(layer=1, longitude=4.75)}
spot = xr.zeros_like(chance)
for colour, place in balls.items():
    here = (spot.layer == place["layer"]) & (spot.longitude == place["longitude"]) & (spot.latitude == tee.latitude)
    world = world.pour(colour, 0.1 * here)

worlds = [world]  # every moment is a value: a list of worlds is the film, and all the bookmarks
while not worlds[-1].finished:
    worlds.append(worlds[-1].step())
end, bookmark = worlds[-1], worlds[3]
score = {colour: end.rained(hole, colour) for colour in balls}

# What if it never rains again after 3 o'clock? The water that doesn't fall stays in the air.
dry = wam.imagine(weather, rain=weather.rain.where(weather.time.dt.hour <= 3, 0))
drought = bookmark.fork(weather=dry).play()
replay = bookmark.play()

page = wam.share(world.flow, hole, near, "rain-golf.html")  # the table itself: a friend can shoot from anywhere
print({k: f"{v:.1%}" for k, v in score.items()}, f"in {time.perf_counter() - start:.1f} s")

assert abs(score["caddy"] / par - 1) < 1e-9, "the caddy lies"  # asked: 25%. The table gives this
assert max(score["west low"], score["west high"]) < score["caddy"] / 2, "wrong wind"
for colour in balls:
    assert abs(sum(end.balance(colour).values()) - 1) < 1e-9, f"{colour} leaks"
assert drought.rained(hole, "caddy") < score["caddy"] / 10, "changing the weather did nothing"
assert drought.balance("caddy")["unexplained"] < 1.2 * end.balance("caddy")["unexplained"], "rain got another name"
assert (replay.air["caddy"] == end.air["caddy"]).all(), "a rewind changes the future"
assert time.perf_counter() - start < 10, "too slow to be fun"
html = Path(page).read_text()
assert len(html) < 5e6 and 'src="http' not in html, "can't mail this to a friend"
