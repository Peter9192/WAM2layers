"""Track moisture back in time or forward, for two examples with the data of our tests.

Where did the rain in the Rhine basin come from, and where does the evaporation of Lake Volta rain
out? Run it from the root of the repository:

    uv run src/wam2layers/scripts/tracking.py backward
    uv run src/wam2layers/scripts/tracking.py forward
"""

import sys
from pathlib import Path

import xarray as xr

from wam2layers.io import add_transport
from wam2layers.tracking import create_tags, track

FOLDER = "tests/test_data/verify_output/preprocessed_data"
BACKWARD = sys.argv[1] == "backward"
if BACKWARD:
    DAY, REGION = "2022-08-31", "tests/test_data/region_rhine.nc"
    TAG_PERIOD = "2022-08-31T12:00", "2022-08-31T23:00"
else:
    DAY, REGION = "1979-07-01", "tests/test_data/region_lake_volta.nc"
    TAG_PERIOD = "1979-07-01T00:00", "1979-07-01T12:00"
OUTPUT = Path("output")
# There is an output file for each of these periods, from one hour to the other
PERIODS = [(0, 6), (6, 12), (12, 18), (18, 23)]

wam_input = xr.open_dataset(f"{FOLDER}/{DAY}_fluxes_storages.nc").load()
if "fz" not in wam_input:  # a file of an older version
    wam_input = add_transport(wam_input)
region = xr.open_dataarray(REGION).squeeze(drop=True)  # 1 inside, and 0 outside

# Back in time, the last period comes first. Each one continues from the output of the one before
output = None
for first, last in PERIODS[::-1] if BACKWARD else PERIODS:
    period = wam_input.isel(time=slice(first, last + 1))
    tags = create_tags(region, period, *TAG_PERIOD)
    # What we tag decides the direction: rain goes back in time, and evaporation goes forward
    if BACKWARD:
        output = track(period, rain=tags, previous=output)
    else:
        output = track(period, evaporation=tags, previous=output)
    print(output[["tagged", "found"]].sum())

    # Write a file, with the names that these files have always had
    lower, upper = output.isel(layer=0, drop=True), output.isel(layer=1, drop=True)
    maps = xr.Dataset(
        {
            "losses": output.left_domain + output.lost,
            "gains": output.gained,
            "s_track_lower_restart": lower.in_atmosphere,
            "s_track_upper_restart": upper.in_atmosphere,
        }
    )
    if BACKWARD:  # all evaporation comes from the lower layer
        maps["tagged_precip"] = output.tagged
        maps["e_track"] = lower.found
        name = f"backtrack_{DAY}T{first:02}-00.nc"
    else:
        maps["tagged_evap"] = output.tagged
        maps["p_track_lower"] = lower.found
        maps["p_track_upper"] = upper.found
        name = f"forwardtrack_{DAY}T{last:02}-00.nc"
    OUTPUT.mkdir(exist_ok=True)
    maps.astype("float32").to_netcdf(OUTPUT / name)
