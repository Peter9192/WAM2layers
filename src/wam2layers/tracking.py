"""Moisture tracking in one script: where did the rain in the Rhine basin come from?

This is the whole model in its simplest form, for an example with the data of our tests. Run it
from the root of the repository:

    uv run src/wam2layers/tracking.py

All water is in kg per grid cell, so the size of the cells and the length of the timestep only
matter when we read the input. Arrays are [layer, latitude, longitude]. The lower layer comes
first, the first row is in the north, and the first column in the west.
"""

import numpy as np
import xarray as xr

N_STEPS = 6  # timesteps in each interval of the input
MIXING = 3  # extra exchange between the layers, as a factor of the net exchange

wam_input = xr.open_dataset(
    "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
).transpose("time", "layer", "latitude", "longitude", ...)

# Which part of the rain we tag, in each grid cell
tag = xr.open_dataarray("tests/test_data/region_rhine.nc").values

# The size of the grid cells: height and width [m], and area [m2]
latitude, longitude = wam_input.latitude.values, wam_input.longitude.values
half = (latitude[0] - latitude[1]) / 2
width = longitude[1] - longitude[0]
north = np.radians(np.minimum(latitude + half, 90))[:, None]
south = np.radians(np.maximum(latitude - half, -90))[:, None]
metres_per_degree = 111089.56
dy = 2 * half * metres_per_degree
dx = width * metres_per_degree * (np.cos(north) + np.cos(south)) / 2
area = 6.371e6**2 * np.radians(width) * (np.sin(north) - np.sin(south))

# The outer cells. What gets there leaves the domain
edge = np.ones(tag.shape, dtype=bool)
edge[1:-1, 1:-1] = False

# The water that we follow, in both layers. In the end it is all in one of the totals
tracked = np.zeros((2, *tag.shape))
tagged_total, found_total = np.zeros(tag.shape), np.zeros(tag.shape)
left_total, lost_total, gained_total = 0, 0, 0

# Go back in time: from the last interval of the input to the first one
for i in reversed(range(1, wam_input.time.size)):
    before, after = wam_input.isel(time=i - 1), wam_input.isel(time=i)
    seconds = (after.time - before.time).dt.total_seconds().item()

    # We start with the water at the end of the interval, and go to that at the start
    first, last = after.s.values * area, before.s.values * area

    # What moves in each timestep. Back in time, everything moves the other way
    dt = seconds / N_STEPS
    eastward_wind = -after.fx.values * dy * dt
    northward_wind = -after.fy.values * dx * dt
    # Unknown at the edges, but there we remove the tracked water anyway
    downward = -np.nan_to_num(after.fz.values) * area * dt
    rain = after.precip.values * area * dt
    evaporation = after.evap.values * area * dt

    for j in range(N_STEPS):
        # Within the interval, the amount of water changes linearly
        start = first + j / N_STEPS * (last - first)
        end = first + (j + 1) / N_STEPS * (last - first)

        # The wind can take at most half of the water out of a cell
        most = start / 2
        factor = most / np.maximum(abs(eastward_wind) + abs(northward_wind), most)
        eastward, northward = eastward_wind * factor, northward_wind * factor

        # The exchange between the layers can at most empty the smallest one
        most = ((start + end) / 2).min(axis=0) / (1 + MIXING)
        down = np.clip(downward, -most, most)

        # All water that moves takes along the same fraction of tracked water
        fraction = np.minimum(tracked / start, 1)

        # Back in time, rain enters the atmosphere. It comes from both layers
        tagged = tag * rain * start / start.sum(axis=0)
        tracked = tracked + tagged

        # And evaporation leaves the atmosphere, out of the lower layer
        found = evaporation * fraction[0]
        tracked[0] -= found

        # Wind between each cell and the one to the west
        flow = (eastward[:, :, :-1] + eastward[:, :, 1:]) / 2
        moves = flow * np.where(flow > 0, fraction[:, :, :-1], fraction[:, :, 1:])
        tracked[:, :, 1:] += moves
        tracked[:, :, :-1] -= moves

        # Wind between each cell and the one to the south
        flow = (northward[:, :-1] + northward[:, 1:]) / 2
        moves = flow * np.where(flow > 0, fraction[:, 1:], fraction[:, :-1])
        tracked[:, :-1] += moves
        tracked[:, 1:] -= moves

        # Between the layers: the net exchange, and mixing with as much up as down
        lower, upper = fraction
        moves = down * np.where(down > 0, upper, lower)
        moves += MIXING * abs(down) * (upper - lower)
        tracked[0] += moves
        tracked[1] -= moves

        # What reaches the edge leaves the domain
        left_total += (edge * tracked).sum()
        tracked = tracked * ~edge

        # There can't be more tracked water than water. What doesn't fit in one layer goes to
        # the other one, and what still doesn't fit is lost
        too_much = np.maximum(tracked - end, 0)
        tracked = tracked - too_much + too_much[::-1]
        lost_total += np.maximum(tracked - end, 0).sum()
        gained_total += np.maximum(-tracked, 0).sum()
        tracked = np.clip(tracked, 0, end)

        tagged_total += tagged.sum(axis=0)
        found_total += found

for name, water in {
    "evaporated in the domain": found_total.sum(),
    "came from outside the domain": left_total,
    "was in the atmosphere at the start": tracked.sum(),
    "is lost, because it didn't fit": lost_total,
    "is gained, to prevent negative amounts": -gained_total,
}.items():
    print(f"{100 * water / tagged_total.sum():6.2f}% of the rain {name}")

dims = ["latitude", "longitude"]
output = xr.DataArray(found_total / area, {name: wam_input[name] for name in dims})
output.attrs = {"units": "mm", "long_name": "evaporation that became tagged rain"}
output.to_netcdf("e_track.nc")
