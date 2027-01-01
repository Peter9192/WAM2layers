# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers[viz]", "regionmask"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../..", editable = true }
# ///
"""Where did the rain of July 2022 come from, in the basin of the Yarlung Zangbo in Tibet?

uv run examples/catchments.py yarlung_zangbo
uv run examples/tibetan-plateau/yarlung_zangbo.py

It downloads 62 days of preprocessed ERA5, and keeps the part that we need: 3 GB. If it stops, start
it again: it skips what is there.
"""

from pathlib import Path

import pandas as pd
import regionmask
import xarray as xr

import wam2layers as wam
from wam2layers.download_preprocessed import download_from_config
from wam2layers.tracking import get_budget
from wam2layers.utils.grid import get_cell_sizes

basin = "yarlung_zangbo.shp"
month = "2022-07-01", "2022-08-01"  # the rain that we follow
days = pd.date_range("2022-06-01", "2022-07-31")  # back until a month before
domain = (-40, -30, 140, 75)  # west, south, east, north
one_day = pd.Timedelta("1D")

# Download. The last day ends with the first hour of the next one
files = "data/{date}_fluxes_storages.nc"
for day in pd.date_range(days[0], days[-1] + one_day).strftime("%Y-%m-%d"):
    if not Path(files.format(date=day)).exists():
        download_from_config(
            preprocessed_data_folder=Path("data"),
            preprocess_start_date=day,
            preprocess_end_date=day,
            tracking_domain=domain,
        )
grid = xr.open_dataset(files.format(date=month[0]))
region = wam.load_region(basin, grid)

# Track back, one day at a time
output, parts = None, []
for day in days[::-1]:
    wam_input = wam.read_input(files, day, day + one_day)
    tags = wam.create_tags(region, wam_input, *month)
    output = wam.track(wam_input, rain=tags, timestep=300, previous=output)
    parts.append(output)
output = wam.combine(parts)
wam.write_output(output, "output")

# How much came from the basin, and from the whole plateau: one of the regions of the IPCC
plateau = wam.load_region(regionmask.defined_regions.ar6.land["TIB"].polygon, grid)
kg = output.found.sum("layer") * get_cell_sizes(output)[0]
tagged = (output.tagged * get_cell_sizes(output)[0]).sum()
budget = get_budget(output)
budget["from the basin itself"] = 100 * float((kg * region).sum() / tagged)
budget["from the plateau"] = 100 * float((kg * plateau).sum() / tagged)
print(pd.Series(budget).round(2).to_string())  # % of the tagged rain
print("tagged (mm):", float(tagged / (region * get_cell_sizes(output)[0]).sum()))
print("smallest flux_factor:", output.flux_factor.min().item())

fig, _ = wam.plot_output(output, region)
fig.savefig("yarlung_zangbo.png", dpi=80)
