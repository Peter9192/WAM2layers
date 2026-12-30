"""Moisture tracking in one script, back in time or forward.

This is the whole model in its simplest form, for two examples with the data of our tests: where did
the rain in the Rhine basin come from, and where does the evaporation of Lake Volta rain out?
Run it from the root of the repository:

    uv run src/wam2layers/scripts/tracking.py backward
    uv run src/wam2layers/scripts/tracking.py forward

All water is in kg per grid cell, so the size of the cells and the length of the timestep only
matter when we read the input. Arrays are [layer, latitude, longitude]. The lower layer comes
first, the first row is in the north, and the first column in the west.
"""

import sys
from pathlib import Path

import numpy as np
import xarray as xr

FOLDER = "tests/test_data/verify_output/preprocessed_data"
BACKWARD = sys.argv[1] == "backward"
if BACKWARD:
    DAY, REGION = "2022-08-31", "tests/test_data/region_rhine.nc"
    TAG_START, TAG_END = 12, 23  # tag the rain between these hours
else:
    DAY, REGION = "1979-07-01", "tests/test_data/region_lake_volta.nc"
    TAG_START, TAG_END = 0, 12  # tag the evaporation between these hours
OUTPUT = Path("output")
OUTPUT_HOURS = 6  # write a file at 6:00, 12:00, et cetera
N_STEPS = 6  # timesteps in each hour of the input
MIXING = 3  # extra exchange between the layers, as a factor of the net exchange

wam_input = xr.open_dataset(f"{FOLDER}/{DAY}_fluxes_storages.nc").load()
for name in ["s", "fx", "fy"]:
    layers = [wam_input[f"{name}_lower"], wam_input[f"{name}_upper"]]
    wam_input[name] = xr.concat(layers, "layer")
wam_input = wam_input.transpose("time", "layer", "latitude", "longitude")
region = xr.open_dataarray(REGION).values  # 1 inside, and 0 outside

# The size of the grid cells: height and width [m], and area [m2]
latitude, longitude = wam_input.latitude.values[:, None], wam_input.longitude.values
step_y, step_x = latitude[0, 0] - latitude[1, 0], longitude[1] - longitude[0]
north, south = np.radians(latitude + step_x / 2), np.radians(latitude - step_x / 2)
dy = step_y * 111089.56  # metres per degree
dx = step_x * 111089.56 * (np.cos(north) + np.cos(south)) / 2
north, south = (
    north.clip(max=np.pi / 2),
    south.clip(min=-np.pi / 2),
)  # not over the poles
area = 6.371e6**2 * np.radians(step_x) * (np.sin(north) - np.sin(south))

# The outer cells. What gets there leaves the domain
edge = np.ones(region.shape, dtype=bool)
edge[1:-1, 1:-1] = False

# The water that we follow, in both layers, and maps with the totals for the output
tracked = np.zeros((2, *region.shape))
tagged_total, losses, gains = np.zeros((3, *region.shape))
found_total = np.zeros((2, *region.shape))

# Go through the hours of the input. Back in time, the last one comes first
order = -1 if BACKWARD else 1
for i in range(1, wam_input.time.size)[::order]:
    earlier, later = wam_input.isel(time=i - 1), wam_input.isel(time=i)
    seconds = 3600 / N_STEPS

    for j in range(N_STEPS)[::order]:
        # The water before and after this timestep. Within the hour, it changes linearly
        before = (earlier.s + j / N_STEPS * (later.s - earlier.s)).values * area
        after = (earlier.s + (j + 1) / N_STEPS * (later.s - earlier.s)).values * area

        # All that moves. For the wind, we use the value halfway the timestep. Rain and evaporation
        # are already the average over this hour, with the time at the end of it
        halfway = earlier + (j + 0.5) / N_STEPS * (later - earlier)
        eastward = halfway.fx.values * dy * seconds
        northward = halfway.fy.values * dx * seconds
        rain = later.precip.values * area * seconds
        evaporation = later.evap.values * area * seconds

        # Back in time, we start with the water after the timestep
        start, end = (after, before) if BACKWARD else (before, after)

        # The wind can take at most half of the water out of a cell
        most = start / 2
        factor = most / np.maximum(abs(eastward) + abs(northward), most)
        eastward, northward = eastward * factor, northward * factor

        # The input has no vertical flux. It is what is missing in the balance: the change of the
        # water, plus what the wind and the rain take away, minus evaporation
        mean = (before + after) / 2
        missing = after - before + rain * mean / mean.sum(axis=0)
        missing += np.gradient(eastward, axis=2) - np.gradient(northward, axis=1)
        missing[0] -= evaporation
        # One flux can't close the balance of both layers. Choose it so that what is still missing
        # is in proportion to the water in each layer
        downward = missing[0] - after[0] / after.sum(axis=0) * missing.sum(axis=0)
        # With the mixing, it can at most empty the smallest layer
        most = mean.min(axis=0) / (1 + MIXING)
        downward = np.clip(downward, -most, most)

        # Back in time, the wind and the vertical flux go the other way
        if BACKWARD:
            eastward, northward, downward = -eastward, -northward, -downward

        # All water that moves takes along the same fraction of tracked water
        fraction = np.minimum(tracked / start, 1)

        # Back in time, rain enters the atmosphere, and evaporation leaves it. Rain is from both
        # layers, in proportion to their water, and evaporation only goes into the lower one
        rain = rain * start / start.sum(axis=0)
        evaporation = np.stack([evaporation, 0 * evaporation])
        enters, leaves = (rain, evaporation) if BACKWARD else (evaporation, rain)
        hour = earlier.time.dt.hour.item() + (j + BACKWARD) / N_STEPS  # where we start
        tag = region if TAG_START <= hour <= TAG_END else 0 * region
        tagged = tag * enters
        found = fraction * leaves
        tracked = tracked + tagged - found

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
        moves = downward * np.where(downward > 0, upper, lower)
        moves += MIXING * abs(downward) * (upper - lower)
        tracked[0] += moves
        tracked[1] -= moves

        # What reaches the edge leaves the domain
        left = tracked * edge
        tracked = tracked - left

        # There can't be more tracked water than water. What doesn't fit in one layer goes to
        # the other one, and what still doesn't fit is lost
        too_much = np.maximum(tracked - end, 0)
        tracked = tracked - too_much + too_much[::-1]
        fits = np.clip(tracked, 0, end)
        lost, gained = np.maximum(tracked - fits, 0), np.maximum(fits - tracked, 0)
        tracked = fits

        tagged_total += tagged.sum(axis=0)
        found_total += found
        losses += (left + lost).sum(axis=0)
        gains += gained.sum(axis=0)

    # Write the totals of the last hours, in mm, and start again from zero
    hour = (earlier if BACKWARD else later).time.dt.hour.item()
    if hour % OUTPUT_HOURS == 0 or hour == 23:
        maps = {
            "losses": losses,
            "gains": gains,
            "s_track_lower_restart": tracked[0],
            "s_track_upper_restart": tracked[1],
        }
        if BACKWARD:  # all evaporation comes from the lower layer
            maps |= {"tagged_precip": tagged_total, "e_track": found_total[0]}
        else:
            maps |= {"tagged_evap": tagged_total}
            maps |= {"p_track_lower": found_total[0], "p_track_upper": found_total[1]}
        dims = ["latitude", "longitude"]
        output = xr.Dataset(coords={name: wam_input[name] for name in dims})
        for name, water in maps.items():
            mm = (water / area).astype("float32")
            output[name] = (dims, mm, {"units": "mm"})
        OUTPUT.mkdir(exist_ok=True)
        prefix = "backtrack" if BACKWARD else "forwardtrack"
        output.to_netcdf(OUTPUT / f"{prefix}_{DAY}T{hour:02}-00.nc")
        kg = f"{tagged_total.sum():.3g} kg tagged, {found_total.sum():.3g} kg found"
        print(f"{DAY}T{hour:02}: {kg}")
        tagged_total, losses, gains = np.zeros((3, *region.shape))
        found_total = np.zeros((2, *region.shape))
