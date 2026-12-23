"""Where did Rhine's rain come from? Run in the root of the repository."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import wam2layers as wam

DATA = "tests/test_data/"
# Forcing is a plain dataset: water, east, north (time, layer, latitude, longitude), rain and evaporation (time,
# latitude, longitude). A rain value covers the hour that ends at its time.
forcing = wam.open_forcing(DATA + "verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc")
rhine = wam.region(DATA + "region_rhine.nc", forcing)
late = wam.during(forcing, "2022-08-31T12")
box = wam.region([0, 48, 6, 52], forcing)

# What you tag decides the direction: rain has origins, evaporation has a fate.
origin = wam.track(forcing, rain=rhine * late)
fate = wam.track(forcing, evaporation=box, every="1h")

# All tagged rain has an address: ground, edge, air or unexplained by the weather data.
kg = wam.budget(origin)
print({name: f"{float(kg[name] / kg.tagged):.1%}" for name in ("found", "edge", "in_air", "unexplained")})
assert abs(kg.found + kg.edge + kg.in_air + kg.unexplained - kg.tagged) < 1e-9 * kg.tagged

# The same water, seen from both ends: evaporated in the box, rained on the Rhine.
seen_backward = float((origin.found * box * origin.area).sum())
afternoon = late.isel(time=slice(1, None))
seen_forward = float((fate.found * rhine * afternoon * fate.area).sum())
print(f"box to Rhine: {seen_backward:.6e} kg backward, {seen_forward:.6e} kg forward")
assert seen_backward > 0 and abs(seen_backward / seen_forward - 1) < 1e-9

# Known answers in made-up air: one layer with 20 mm of water, 10 mm/day of rain and evaporation.
rate, seconds = 10 / 86400, 23 * 3600
grid = dict(hours=23, latitude=forcing.latitude, longitude=forcing.longitude, water=20)
new = wam.track(wam.made_up(rain=rate, evaporation=rate, **grid), evaporation=1)
in_air = 20 * (1 - np.exp(-seconds * rate / 20))  # what evaporated since the start, and is still there
assert abs(float(new.in_air.mean()) / in_air - 1) < 0.01
assert abs(float(new.found.mean()) / (rate * seconds - in_air) - 1) < 0.01
# With a south wind of 5 m/s, water from 47 N in the first hour ends 5 m/s * 22.5 hours further north.
windy = wam.made_up(north=5, evaporation=rate, **grid)
row = (windy.latitude == 47) * wam.during(windy, stop=windy.time.values[1])
puff = wam.track(windy, evaporation=row)
puff = puff.in_air * puff.area
moved = float((puff * puff.latitude).sum() / puff.sum()) - 47
print(f"moved {moved:.2f} degrees north, theory {5 * 22.5 * 3600 / 111195:.2f}")
assert abs(moved / (5 * 22.5 * 3600 / 111195) - 1) < 0.02

# Every row its own tracer: an extra dimension of the tag is an extra tracer, nothing more.
rows = xr.DataArray(np.eye(41), dims=("row", "latitude"), coords={"latitude": forcing.latitude})
by_row = wam.track(forcing, rain=rhine * late * rows).found.sum("row")
assert abs(by_row - origin.found).max() < 1e-9 * origin.found.max()

# The step and everything it needs, with its explanation, fits in one sitting.
assert len((Path(wam.__file__).parent / "moves.py").read_text().splitlines()) <= 230

origin.found.plot(cbar_kwargs={"label": "mm that became rain on the Rhine"})
rhine.plot.contour(levels=[0.5], colors="black")
plt.savefig("origin.png")
