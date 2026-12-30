"""Track moisture back in time or forward, for two examples with the data of our tests.

Where did the rain in the Rhine basin come from, and where does the evaporation of Lake Volta rain
out? Run it from the root of the repository:

    uv run src/wam2layers/scripts/tracking.py backward
    uv run src/wam2layers/scripts/tracking.py forward
"""

import sys

import xarray as xr

from wam2layers.io import FILE, read_input, write_output
from wam2layers.tracking import create_tags, track

FOLDER = "tests/test_data/verify_output/preprocessed_data"
BACKWARD = sys.argv[1] == "backward"
if BACKWARD:
    DAY, REGION = "2022-08-31", "tests/test_data/region_rhine.nc"
    TAG_PERIOD = "2022-08-31T12:00", "2022-08-31T23:00"
else:
    DAY, REGION = "1979-07-01", "tests/test_data/region_lake_volta.nc"
    TAG_PERIOD = "1979-07-01T00:00", "1979-07-01T12:00"
# There is an output file for each of these periods
HOURS = [("00:00", "06:00"), ("06:00", "12:00"), ("12:00", "18:00"), ("18:00", "23:00")]

region = xr.open_dataarray(REGION).squeeze(drop=True)  # 1 inside, and 0 outside

# Back in time, the last period comes first. Each one continues from the output of the one before
output = None
for first, last in HOURS[::-1] if BACKWARD else HOURS:
    wam_input = read_input(f"{FOLDER}/{FILE}", f"{DAY}T{first}", f"{DAY}T{last}")
    tags = create_tags(region, wam_input, *TAG_PERIOD)
    # What we tag decides the direction: rain goes back in time, and evaporation goes forward
    if BACKWARD:
        output = track(wam_input, rain=tags, previous=output)
    else:
        output = track(wam_input, evaporation=tags, previous=output)
    print(output[["tagged", "found"]].sum())

    write_output(output, "output")
