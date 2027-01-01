# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers[viz,arco]", "regionmask"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../..", editable = true }
# ///
"""Where does the evaporation of three regions rain out, in as many climate models as possible?

uv run examples/climate-models/climate_models.py

It reads a week from every CMIP6 model in the cloud of Google that has enough data, now and in the
future, and that takes 1 to 2 hours. If it stops, start it again: it continues with the next model.
A model that doesn't work is a result too: the table says why.
"""

import logging
from pathlib import Path

import cloud_cmip6
import cmocean
import numpy as np
import pandas as pd
import regionmask
import xarray as xr

import wam2layers as wam
from wam2layers.analysis.visualization import draw_map, make_maps
from wam2layers.utils.grid import get_cell_sizes

logging.basicConfig(level=logging.WARNING)

weeks = {
    "historical": ("2010-07-10", "2010-07-17"),
    "ssp585": ("2090-07-10", "2090-07-17"),
}
regions = {"AMZ": "Amazon", "WAF": "West Africa", "SAS": "South Asia"}  # of SREX
# Not further to the poles, because the cells are too narrow there for this timestep
box = (-180, -60, 180, 75)  # west, south, east, north
smaller_boxes = {"FGOALS-g3": (-180, -59, 180, 59)}  # it has other rows further away
timestep = 600  # seconds

if not Path("catalog.csv").exists():
    pd.read_csv(cloud_cmip6.CATALOG, dtype=str).to_csv("catalog.csv")
catalog = pd.read_csv("catalog.csv", dtype=str)
catalog = catalog[catalog.experiment_id.isin(weeks)]
runs = cloud_cmip6.find_runs(catalog)
# One member and grid for each model and experiment
runs = runs.reset_index(["member_id", "grid_label"]).groupby(level=[0, 1]).first()

Path("input").mkdir(exist_ok=True)
rows = []
for (model, experiment), run in runs.iterrows():
    row = {"model": model, "experiment": experiment, "member": run.member_id}
    rows.append(row)
    file = Path(f"input/{model}_{experiment}.nc")
    failed = Path(f"input/{model}_{experiment}.txt")
    if not file.exists() and not failed.exists():
        try:
            wam_input = cloud_cmip6.preprocess(
                run, *weeks[experiment], smaller_boxes.get(model, box)
            )
            wam_input.to_netcdf(f"{file}.part")
            Path(f"{file}.part").rename(file)
        except (ValueError, KeyError) as error:
            failed.write_text(f"{error}")
    if failed.exists():
        row["data"] = f"doesn't work: {failed.read_text()}"
        print(row, flush=True)
        continue

    wam_input = xr.open_dataset(
        file, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)
    ).load()
    row["data"] = wam_input.attrs["comment"]
    grid = f"{wam_input.latitude.diff('latitude').median():.1f}"
    row["cells"] = f"{grid[1:]} x {wam_input.longitude.diff('longitude').median():.1f}"
    row["residual"] = float(abs(wam_input.residual).mean()) * 86400  # mm per day
    for abbreviation, name in regions.items():
        shape = regionmask.defined_regions.srex[abbreviation].polygon
        region = wam.load_region(shape, wam_input)
        folder = Path("output", f"{model}_{experiment}_{abbreviation}")
        if list(folder.glob("*.nc")):
            [output_file] = folder.glob("*.nc")
            output = wam.read_output(output_file)
        else:
            tags = wam.create_tags(region, wam_input, *weeks[experiment])
            output = wam.track(wam_input, evaporation=tags, timestep=timestep)
            wam.write_output(output, folder)
        kg = output * get_cell_sizes(output)[0]
        tagged = float(kg.tagged.sum())
        rain = kg.found.sum("layer")
        row[f"{name}: rained out (%)"] = 100 * float(rain.sum()) / tagged
        row[f"{name}: there (%)"] = 100 * float((rain * region).sum()) / tagged
    row["limited cells (%)"] = 100 * float((output.flux_factor < 1).mean())
    print(row, flush=True)

table = pd.DataFrame(rows).round(1)
table.to_csv("climate_models.csv", index=False)
print(table.drop(columns="data").to_string())

# One map for each model: where the evaporation of all three regions rained out in 2010
names = [
    row["model"] for row in rows if row["experiment"] == "historical" and "cells" in row
]
columns = 4
grid = xr.open_dataset(f"input/{names[0]}_historical.nc")
fig, axes = make_maps(grid, rows=int(np.ceil(len(names) / columns)), columns=columns)
for ax, model in zip(axes, names, strict=False):
    files = Path("output").glob(f"{model}_historical_*/*.nc")
    found = sum(wam.read_output(file).found.sum("layer") for file in files)
    draw_map(ax, found, model, "mm", cmocean.cm.rain)
    ax.collections[0].colorbar.remove()
    ax.collections[0].set_clim(0, 20)
for ax in axes[len(names) :]:
    ax.remove()
fig.colorbar(axes[0].collections[0], ax=axes[: len(names)], label="mm", extend="max")
fig.savefig("climate_models.png", dpi=40)
