# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers[arco]"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../..", editable = true }
# ///
"""Track the rain of the flood of July 2021 back, without files with preprocessed data.

uv run examples/own-workflow/on_the_fly.py

Each day is downloaded, prepared and tracked, and then we don't need it any more.
"""

import logging

import pandas as pd

import wam2layers as wam
from wam2layers.datasets import arco_era5
from wam2layers.utils.memory import log_peak_memory

logging.basicConfig(level=logging.INFO, format="%(message)s")

days = pd.date_range("2021-07-10", "2021-07-14")
rain = "2021-07-13", "2021-07-15"  # the two days that we tag
region = 4, 48, 8, 52  # west, south, east, north
domain = -10, 40, 20, 60

output, parts = None, []
for day in days[::-1]:  # from the last day to the first
    period = day, day + pd.Timedelta("1D")
    arco_era5.download(*period, domain, "data")
    wam_input = arco_era5.preprocess(*period, domain, "data")
    tags = wam.create_tags(wam.load_region(region, wam_input), wam_input, *rain)
    output = wam.track(wam_input, rain=tags, timestep=300, previous=output)
    parts.append(output)
wam.write_output(wam.combine(parts), "output")
log_peak_memory()
