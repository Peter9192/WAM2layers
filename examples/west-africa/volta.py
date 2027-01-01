# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers[viz]"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../..", editable = true }
# ///
"""Where does the water rain out that evaporates around Lake Volta in Ghana?

uv run examples/west-africa/volta.py

It downloads 62 days of preprocessed ERA5, and keeps the part that we need: 2 GB. If it stops, start
it again: it skips what is there.
"""

from pathlib import Path

import pandas as pd

import wam2layers as wam
from wam2layers.download_preprocessed import download_from_config
from wam2layers.tracking import get_budget
from wam2layers.utils.grid import get_cell_sizes

region = (-1, 6.5, 1, 8)  # west, south, east, north
domain = (-60, -40, 60, 50)
tagging = "1998-07-01", "1998-08-01"  # the evaporation of July
days = pd.date_range("1998-07-01", "1998-08-30")  # we keep following it in August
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

# Track forward, one day at a time
output, parts = None, []
for day in days:
    wam_input = wam.read_input(files, day, day + one_day)
    tagged_region = wam.load_region(region, wam_input)
    tags = wam.create_tags(tagged_region, wam_input, *tagging)
    output = wam.track(wam_input, evaporation=tags, previous=output)
    parts.append(output)
output = wam.combine(parts)
wam.write_output(output, "output")

# Where it went, in % of what we tagged
kg = output.found.sum("layer") * get_cell_sizes(output)[0]
tagged = (output.tagged * get_cell_sizes(output)[0]).sum()
budget = get_budget(output)
budget["found in the region itself"] = float(100 * (kg * tagged_region).sum() / tagged)
print(pd.Series(budget).round(2).to_string())
print("smallest flux_factor:", output.flux_factor.min().item())

fig, _ = wam.plot_output(output, tagged_region)
fig.savefig("volta.png", dpi=100)
