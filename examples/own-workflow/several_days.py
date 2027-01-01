# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers[arco]"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../..", editable = true }
# ///
"""Prepare several days at the same time, each in its own process, and then track.

uv run examples/own-workflow/several_days.py

It uses the data that on_the_fly.py downloaded, so run that first, in the same folder.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import xarray as xr

import wam2layers as wam
from wam2layers.datasets import arco_era5

days = pd.date_range("2021-07-10", "2021-07-14")
rain = "2021-07-13", "2021-07-15"  # the two days that we tag
region = 4, 48, 8, 52  # west, south, east, north
domain = -10, 40, 20, 60
processes = 3  # each needs memory for one day of data


def prepare(day):
    """Write the input for the tracking of one day, from midnight to midnight."""
    period = day, day + pd.Timedelta("1D")
    wam_input = arco_era5.preprocess(*period, domain, "data")
    units = {"time": {"units": "seconds since 1900-01-01"}}
    wam_input.to_netcdf(f"input/{day:%Y-%m-%d}.nc", encoding=units)


# Python starts this file again for each process, so only the first one should do this
if __name__ == "__main__":
    Path("input").mkdir(exist_ok=True)
    with ProcessPoolExecutor(processes) as pool:
        list(pool.map(prepare, days))  # the list makes it stop if a day went wrong

    # The tracking needs the days one after the other
    output, parts = None, []
    for day in days[::-1]:
        wam_input = xr.open_dataset(f"input/{day:%Y-%m-%d}.nc").load()
        tags = wam.create_tags(wam.load_region(region, wam_input), wam_input, *rain)
        output = wam.track(wam_input, rain=tags, timestep=300, previous=output)
        parts.append(output)
    wam.write_output(wam.combine(parts), "output_several_days")
