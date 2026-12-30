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

from wam2layers.transport import calculate_fz
from wam2layers.utils.grid import get_cell_sizes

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

# The size of the grid cells: area [m2], height and width [m]
area, dy, dx = get_cell_sizes(wam_input)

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

    # How much water moves, on average in this hour. For rain and evaporation that is in the input.
    # For the wind, we use the mean of the values at the start and end
    wind = (earlier + later) / 2
    fx, fy = wind.fx.values, wind.fy.values
    precip, evap = later.precip.values, later.evap.values
    # The vertical flux is what is missing in the balance of the water in both layers
    fz, _ = calculate_fz(
        fx, fy, precip, evap, earlier.s.values, later.s.values, area, dy, dx, dt=3600
    )

    # In kg per grid cell and timestep
    before, after = earlier.s.values * area, later.s.values * area
    eastward_wind = fx * dy * seconds
    northward_wind = fy * dx * seconds
    # Unknown at the edges, but there we remove the tracked water anyway
    vertical = np.nan_to_num(fz) * area * seconds
    rain = precip * area * seconds
    evaporation = evap * area * seconds

    # Back in time, everything goes the other way: we start with the water after this hour
    if BACKWARD:
        before, after = after, before
        eastward_wind, northward_wind = -eastward_wind, -northward_wind
        vertical = -vertical

    for j in range(N_STEPS):
        # The water at the start and end of this timestep. Within the hour, it changes linearly
        start = before + j / N_STEPS * (after - before)
        end = before + (j + 1) / N_STEPS * (after - before)

        # The wind can take at most half of the water out of a cell
        most = start / 2
        factor = most / np.maximum(abs(eastward_wind) + abs(northward_wind), most)
        eastward, northward = eastward_wind * factor, northward_wind * factor

        # With the mixing, the vertical flux can at most empty the smallest layer
        most = ((start + end) / 2).min(axis=0) / (1 + MIXING)
        downward = np.clip(vertical, -most, most)

        # All water that moves takes along the same fraction of tracked water
        fraction = np.minimum(tracked / start, 1)

        # Back in time, rain enters the atmosphere, and evaporation leaves it. Rain is from both
        # layers, in proportion to their water, and evaporation only goes into the lower one
        from_layers = rain * start / start.sum(axis=0)
        into_layers = np.stack([evaporation, 0 * evaporation])
        if BACKWARD:
            enters, leaves = from_layers, into_layers
        else:
            enters, leaves = into_layers, from_layers
        hour = earlier.time.dt.hour  # where this hour starts
        tag = region if TAG_START <= hour < TAG_END else 0 * region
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
