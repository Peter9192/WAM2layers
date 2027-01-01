# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers[viz,arco]"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../..", editable = true }
# ///
"""Where did the rain of Storm Daniel come from? In Greece, in Libya, and around the storm itself.

uv run examples/storm-daniel/storm_daniel.py

It downloads 22 days of preprocessed ERA5, and keeps the part that we need: 1 GB. If it stops, start
it again: it skips what is there.
"""

from pathlib import Path

import cartopy.io.shapereader
import cmocean
import numpy as np
import pandas as pd
import xarray as xr

import wam2layers as wam
from wam2layers.analysis.visualization import draw_map, make_maps
from wam2layers.datasets import arco_era5
from wam2layers.download_preprocessed import download_from_config
from wam2layers.tracking import get_budget
from wam2layers.utils.grid import get_cell_sizes

first_day = "2023-08-22"  # we track back to the start of this day
domain = (-100, 0, 80, 75)  # west, south, east, north
timestep = 360  # seconds
radius = 500  # km around the centre of the storm
runs = {  # the region, and the period with rain
    "Greece": ((20, 37, 25, 41), "2023-09-03", "2023-09-09"),
    "Libya": ((20, 30, 25, 34), "2023-09-07", "2023-09-12"),
    "Around the storm": ("storm.nc", "2023-09-05", "2023-09-12"),
}

# Download
files = "data/{date}_fluxes_storages.nc"
for day in pd.date_range(first_day, "2023-09-12").strftime("%Y-%m-%d"):
    if not Path(files.format(date=day)).exists():
        download_from_config(
            preprocessed_data_folder=Path("data"),
            preprocess_start_date=day,
            preprocess_end_date=day,
            tracking_domain=domain,
        )
grid = xr.open_dataset(files.format(date=first_day))

# The region that moves: a circle around the lowest pressure between Italy, Greece and Libya
if not Path("storm.nc").exists():
    hours = pd.date_range("2023-09-05", "2023-09-12", freq="1h")
    era5 = xr.open_zarr(arco_era5.URL, storage_options={"token": "anon"}, chunks=None)
    pressure = era5.mean_sea_level_pressure.sel(
        time=hours, latitude=slice(39, 29), longitude=slice(15, 28)
    ).load()
    lowest = pressure.argmin(["latitude", "longitude"])
    centre = pressure.isel(lowest).to_dataset(name="pressure")  # with its coordinates
    print(centre.to_dataframe()[::12])  # twice a day
    # The distance to the centre over the globe
    (y, x), (y0, x0) = (
        (np.radians(data.latitude), np.radians(data.longitude))
        for data in (grid, centre)
    )
    cosine = np.sin(y) * np.sin(y0) + np.cos(y) * np.cos(y0) * np.cos(x - x0)
    distance = 6371 * np.arccos(cosine.clip(-1, 1))
    (distance < radius).astype(float).rename("storm").to_netcdf("storm.nc")

# Which part of each cell is land
land = wam.load_region(
    cartopy.io.shapereader.natural_earth("50m", "physical", "land"), grid
)
area = get_cell_sizes(grid)[0]  # m2

# Track one day at a time, from the last day to the first
outputs, table = {}, {}
for name, (region, start, end) in runs.items():
    region = wam.load_region(region, grid)
    output, parts = None, []
    for day in pd.date_range(first_day, end, inclusive="left")[::-1]:
        wam_input = wam.read_input(files, day, day + pd.Timedelta("1D"))
        tags = wam.create_tags(region, wam_input, start, end)
        output = wam.track(wam_input, rain=tags, timestep=timestep, previous=output)
        parts.append(output)
    output = outputs[name] = wam.combine(parts)
    wam.write_output(output, f"output/{name}")

    tagged = float((output.tagged * area).sum())  # kg
    from_sea = float((output.found.sum("layer") * (1 - land) * area).sum())
    budget = get_budget(output)
    table[name] = {
        "tagged (Gt)": tagged / 1e12,
        "found (%)": budget["found"],
        "from the sea (%)": 100 * from_sea / tagged,
        "left the domain (%)": budget["left_domain"],
        "smallest flux_factor": output.flux_factor.min().item(),
    }
print(pd.DataFrame(table).T.round(2).to_string())

# Maps, without the parts of the domain where nothing comes from
zoom = {"latitude": slice(65, 15), "longitude": slice(-60, 60)}
fig, axes = make_maps(grid.sel(**zoom), columns=3)
for ax, (name, output) in zip(axes, outputs.items()):
    region = wam.load_region(runs[name][0], grid).sel(**zoom)
    found = output.found.sum("layer").sel(**zoom)
    draw_map(ax, found, name, "mm", cmocean.cm.rain, region)
fig.savefig("storm_daniel.png", dpi=70)
