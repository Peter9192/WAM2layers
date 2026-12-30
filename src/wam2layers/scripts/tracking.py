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

from wam2layers.io import add_transport
from wam2layers.tracking import get_interval, limit, reverse, split, track_step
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
if "fz" not in wam_input:  # a file of an older version
    wam_input = add_transport(wam_input)
wam_input = wam_input.transpose("time", "layer", "latitude", "longitude", ...)
region = xr.open_dataarray(REGION).values  # 1 inside, and 0 outside

# The size of the grid cells [m2]
area, _, _ = get_cell_sizes(wam_input)

# The water that we follow, in both layers, and maps with the totals for the output
tracked = np.zeros((2, *region.shape))
tagged_total, losses, gains = np.zeros((3, *region.shape))
found_total = np.zeros((2, *region.shape))

# Go through the hours of the input. Back in time, the last one comes first
order = -1 if BACKWARD else 1
for i in range(1, wam_input.time.size)[::order]:
    earlier, later = wam_input.isel(time=i - 1), wam_input.isel(time=i)

    # All water that moves in this hour. Back in time, everything goes the other way
    interval = get_interval(wam_input, i)
    if BACKWARD:
        interval = reverse(interval)
    hour = earlier.time.dt.hour  # where this hour starts
    tag = region if TAG_START <= hour < TAG_END else 0 * region

    for step in split(interval, N_STEPS):
        step = limit(step, MIXING)
        tracked, amounts = track_step(tracked, step, tag, BACKWARD, MIXING)
        tagged_total += amounts["tagged"]
        found_total += amounts["found"]
        losses += amounts["left_domain"] + amounts["lost"]
        gains += amounts["gained"]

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
