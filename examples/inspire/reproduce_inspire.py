# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers[viz,arco]"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../..", editable = true }
# ///
"""Do we still get the results that we published in INSPIRE? Three days of each event.

uv run examples/inspire/reproduce_inspire.py

INSPIRE (https://doi.org/10.1175/BAMS-D-25-0057.1) compared 14 methods for three cases of extreme
rain. Our own output of version 3.2.1 is in https://doi.org/10.4121/0fb9c4e7-5596-4fec-9390-6da856bc3ba5
(CC BY 4.0). The input is ERA5 on the same model levels, from the cloud of Google, so you don't need
an account. The script removes the original files of each day as soon as it is preprocessed. If it
stops, start it again: it continues with the first day that isn't preprocessed yet.
"""

import shutil
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import cmocean
import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr

import wam2layers as wam
from wam2layers.analysis.visualization import draw_map, find_centre, get_projection
from wam2layers.datasets import arco_era5, era5
from wam2layers.utils.grid import get_cell_sizes, select_domain

# The published results and the regions: 1.7 GB, once
ARCHIVE = "https://data.4tu.nl/file/0fb9c4e7-5596-4fec-9390-6da856bc3ba5/2eb7c961-07ed-4abf-8c8b-b65229fef139"
if not Path("Data4TU").exists():
    urlretrieve(ARCHIVE, "inspire.zip")
    ZipFile("inspire.zip").extractall()

events = {  # the last three days with rain, the region, and the part of the world for the map
    "Pakistan": (
        "2022-08-22",
        "Mask_PakistanFlood_box_lon-180to180.nc",
        (30, -15, 105, 40),
    ),
    "Australia": (
        "2022-02-26",
        "mask_australia_box_lon-180to180.nc",
        (130, -45, -160, 0),  # across the antimeridian
    ),
    "Scotland": (
        "2023-10-06",
        "mask_scotland_box_lon-180to180.nc",
        (-75, 20, 20, 70),
    ),
}
one_day = pd.Timedelta("1D")

# Preprocess: one day at a time, because the original files of a day are 4.2 GB
for event, (first, *_) in events.items():
    Path(event).mkdir(exist_ok=True)
    for day in pd.date_range(first, periods=3):
        file = Path(f"{event}/wam_input_{day:%Y-%m-%d}.nc")
        if not file.exists():
            period = day, day + one_day
            arco_era5.download_model_levels(
                *period, box=(-180, -80, 180, 80), folder="raw"
            )
            wam_input = era5.preprocess(
                *period,
                box=(-180, -80, 180, 80),
                folder="raw",
                clouds=True,
                boundary=111,  # number of a model level, as in INSPIRE
                hours_at_once=1,  # to save memory
            )
            wam_input.to_netcdf(f"{file}.part")
            Path(f"{file}.part").rename(file)
            shutil.rmtree("raw")

# Track: back in time, and write the output of each day
for event, (first, mask, _) in events.items():
    region = xr.open_dataset(f"Data4TU/{event}/{mask}").mask.squeeze(drop=True)
    region = region.rename(lat="latitude", lon="longitude")
    output = None
    for day in pd.date_range(first, periods=3)[::-1]:
        wam_input = xr.open_dataset(f"{event}/wam_input_{day:%Y-%m-%d}.nc")
        tags = region.sel(latitude=wam_input.latitude, longitude=wam_input.longitude)
        output = wam.track(wam_input, rain=tags, timestep=360, previous=output)
        wam.write_output(output, event)

# Compare: the published results on the left, ours on the right
figure = plt.figure(figsize=(14, 15), layout="constrained")
table = {}
for row, (event, (first, _, area)) in enumerate(events.items()):
    totals = {}
    for name, folder in {
        "published": f"Data4TU/{event}/results WAM2layers",
        "now": event,
    }.items():
        days = pd.date_range(first, periods=3)
        files = [f"{folder}/backtrack_{day:%Y-%m-%d}T00-00.nc" for day in days]
        parts = [xr.open_dataset(file)[["e_track", "tagged_precip"]] for file in files]
        totals[name] = xr.concat(parts, "time").sum("time").load()

    # How much of the origin is in another cell than published
    published, now = (
        totals["published"],
        totals["now"].reindex_like(totals["published"]),
    )
    cells = get_cell_sizes(published)[0]
    kg, kg_now = published * cells, now * cells
    share = kg.e_track / kg.e_track.sum()
    moved = abs(kg_now.e_track / kg_now.e_track.sum() - share).sum() / 2
    table[event] = {
        "tagged, published (Gt)": kg.tagged_precip.sum() / 1e12,
        "tagged, now (Gt)": kg_now.tagged_precip.sum() / 1e12,
        "found, published (%)": 100 * kg.e_track.sum() / kg.tagged_precip.sum(),
        "found, now (%)": 100 * kg_now.e_track.sum() / kg_now.tagged_precip.sum(),
        "origin elsewhere (%)": 100 * moved,
    }

    highest = float(select_domain(published, area).e_track.quantile(0.98))
    for column, (name, total) in enumerate(totals.items()):
        origin = select_domain(total, area).e_track
        projection = get_projection(find_centre(origin))
        ax = figure.add_subplot(3, 2, 2 * row + column + 1, projection=projection)
        draw_map(ax, origin, f"{event}, {name}", "mm", cmocean.cm.rain)
        ax.collections[0].set_clim(0, highest)
print(pd.DataFrame(table).T.astype(float).round(1).to_string())
figure.savefig("inspire.png", dpi=70)
