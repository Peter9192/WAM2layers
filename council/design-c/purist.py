"""Where did Rhine's rain come from? Run in the root of the repository."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import wam2layers as wam

# Weather in layers is a plain dataset: water, east, north (time, layer, latitude, longitude),
# rain and evaporation (time, latitude, longitude), with the cell area as coordinate.
weather = wam.Layers(2, mixing=wam.kvf(3)).layered(wam.open_weather("tests/test_data/era5/*.nc", wam.recipes.era5))
area = weather.area
rhine = xr.open_dataarray("tests/test_data/region_rhine.nc").fillna(0)
late = weather.time.dt.hour >= 12
box = ((weather.latitude > 48) & (weather.latitude < 52) & (weather.longitude < 6)) * 1.0

# What you tag decides the direction: rain has origins, evaporation has a fate.
origin = wam.follow(wam.rain(rhine * late), weather)
fate = wam.follow(wam.evaporation(box), weather, every="1h")

# All tagged rain has an address: ground, edge, air or "unexplained by the weather data".
total = float((origin.tagged * area).sum())
places = ["found", "edge", "in_air", "unexplained"]
budget = {name: float((origin[name] * area).sum()) / total for name in places}
print({name: f"{part:.1%}" for name, part in budget.items()})
assert abs(sum(budget.values()) - 1) < 1e-9

# The same water, seen from both ends: evaporated in the box, rained on the Rhine.
seen_backward = float((origin.found * box * area).sum())
seen_forward = float((fate.found * rhine * late * area).sum())
print(f"box to Rhine: {seen_backward:.6e} kg backward, {seen_forward:.6e} kg forward")
assert seen_backward > 0
assert abs(seen_backward / seen_forward - 1) < 1e-9

# Known answers, in made-up air: one layer with 20 mm of water, 10 mm/day of rain and evaporation.
rate, seconds = 10 / 86400, 23 * 3600
made_up = {"water": 20, "east": 0, "north": 0, "rain": rate, "evaporation": rate}
still = weather.isel(layer=[0]) * 0 + xr.Dataset(made_up)
new = wam.follow(wam.evaporation(), still)
in_air = 20 * (1 - np.exp(-seconds * rate / 20))  # what evaporated since the start, and is still there
assert abs(float(new.in_air.mean()) / in_air - 1) < 0.01
assert abs(float(new.found.mean()) / (rate * seconds - in_air) - 1) < 0.01
# With a south wind of 5 m/s, water from 47 N in the first hour ends 5 m/s * 22.5 hours further north.
windy = still.assign(north=still.north + 5 * 20)
puff = wam.follow(wam.evaporation((weather.latitude == 47) * (weather.time.dt.hour == 1)), windy).in_air * area
moved = float((puff * puff.latitude).sum() / puff.sum()) - 47
print(f"moved {moved:.2f} degrees north, theory {5 * 22.5 * 3600 / 111195:.2f}")
assert abs(moved / (5 * 22.5 * 3600 / 111195) - 1) < 0.02

# Every cell its own tracer: an extra dimension of the tag is an extra tracer, nothing more.
rows = xr.DataArray(np.eye(41), dims=("row", "latitude"), coords={"latitude": weather.latitude})
by_row = wam.follow(wam.rain(rhine * late * rows), weather).found.sum("row")
assert abs(by_row - origin.found).max() < 1e-9 * origin.found.max()

# The step and everything it needs, with its explanation, fits in one sitting.
folder = Path(wam.__file__).parent / "core"
assert sum(len(file.read_text().splitlines()) for file in folder.glob("*.py")) <= 350

origin.found.plot(cbar_kwargs={"label": "mm that became rain on the Rhine"})
rhine.plot.contour(levels=[0.5], colors="black")
plt.savefig("origin.png")
