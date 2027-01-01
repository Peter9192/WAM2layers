# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers[viz]"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../..", editable = true }
# ///
"""How much of the rain in the Amazon evaporated there? And how much of its evaporation stays?

uv run examples/catchments.py amazon
uv run examples/amazon/amazon.py

It downloads 91 days of preprocessed ERA5, and keeps the part that we need: 5 GB. If it stops, start
it again: it skips what is there.
"""

from pathlib import Path

import cmocean
import pandas as pd
import xarray as xr

import wam2layers as wam
from wam2layers.analysis.visualization import draw_map, make_maps
from wam2layers.download_preprocessed import download_from_config
from wam2layers.tracking import get_budget
from wam2layers.utils.grid import get_cell_sizes

basin = "amazon.shp"
month = "2019-01-01", "2019-02-01"  # the rain and evaporation that we follow
period = pd.date_range("2018-12-01", "2019-02-28")  # a month before, and a month after
domain = (-100, -60, 30, 40)  # west, south, east, north
one_day = pd.Timedelta("1D")

# Download. The last day ends with the first hour of the next one
files = "data/{date}_fluxes_storages.nc"
for day in pd.date_range(period[0], period[-1] + one_day).strftime("%Y-%m-%d"):
    if not Path(files.format(date=day)).exists():
        download_from_config(
            preprocessed_data_folder=Path("data"),
            preprocess_start_date=day,
            preprocess_end_date=day,
            tracking_domain=domain,
        )
grid = xr.open_dataset(files.format(date=month[0]))
region = wam.load_region(basin, grid)

# The same region and month in both directions, one day at a time
runs = {  # what we tag, and the days in the order of the tracking
    "Origin of the rain": ("rain", period[period < month[1]][::-1]),
    "Where the evaporation rains out": ("evaporation", period[period >= month[0]]),
}
outputs, table = {}, {}
for name, (what, days) in runs.items():
    output, parts = None, []
    for day in days:
        wam_input = wam.read_input(files, day, day + one_day)
        tags = {what: wam.create_tags(region, wam_input, *month)}
        output = wam.track(wam_input, **tags, previous=output)
        parts.append(output)
    output = outputs[name] = wam.combine(parts)
    wam.write_output(output, "output")

    area = get_cell_sizes(output)[0]
    found = output.found.sum("layer")
    tagged = float((output.tagged * area).sum())
    budget = get_budget(output)
    table[name] = {
        "tagged (mm)": tagged / float((region * area).sum()),
        "in the Amazon (%)": 100 * float((found * region * area).sum()) / tagged,
        "found (%)": budget["found"],
        "left the domain (%)": budget["left_domain"],
        "still in the atmosphere (%)": budget["in_atmosphere"],
        "smallest flux_factor": output.flux_factor.min().item(),
    }
print(pd.DataFrame(table).round(2).to_string())

fig, axes = make_maps(grid, columns=2)
for ax, (name, output) in zip(axes, outputs.items()):
    draw_map(ax, output.found.sum("layer"), name, "mm", cmocean.cm.rain, region)
fig.savefig("amazon.png", dpi=80)
