# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers[arco]"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "..", editable = true }
# ///
"""Do we still get the results that we published in INSPIRE? Three days of each event.

uv run scripts/reproduce_inspire.py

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

import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr

import wam2layers as wam
from wam2layers.datasets import arco_era5, era5

# The published results and the regions: 1.7 GB, once
ARCHIVE = "https://data.4tu.nl/file/0fb9c4e7-5596-4fec-9390-6da856bc3ba5/2eb7c961-07ed-4abf-8c8b-b65229fef139"
if not Path("Data4TU").exists():
    urlretrieve(ARCHIVE, "inspire.zip")
    ZipFile("inspire.zip").extractall()

events = {  # the last three days with rain, and the region
    "Pakistan": ("2022-08-22", "Mask_PakistanFlood_box_lon-180to180.nc"),
    "Australia": ("2022-02-26", "mask_australia_box_lon-180to180.nc"),
    "Scotland": ("2023-10-06", "mask_scotland_box_lon-180to180.nc"),
}
one_day = pd.Timedelta("1D")

# Preprocess: one day at a time, because the original files of a day are 3 GB
for event, (first, _) in events.items():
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
            )
            wam_input.to_netcdf(file)
            shutil.rmtree("raw")

# Track: back in time, and write the output of each day
for event, (first, mask) in events.items():
    region = xr.open_dataset(f"Data4TU/{event}/{mask}").mask.squeeze(drop=True)
    region = region.rename(lat="latitude", lon="longitude")
    output = None
    for day in pd.date_range(first, periods=3)[::-1]:
        wam_input = xr.open_dataset(f"{event}/wam_input_{day:%Y-%m-%d}.nc")
        tags = region.sel(latitude=wam_input.latitude, longitude=wam_input.longitude)
        output = wam.track(wam_input, rain=tags, timestep=360, previous=output)
        wam.write_output(output, event)

# Compare: the published results on the left, ours on the right
figure, axes = plt.subplots(3, 2, figsize=(12, 12))
for row, (event, (first, _)) in zip(axes, events.items()):
    origins = []
    for folder in [f"Data4TU/{event}/results WAM2layers", event]:
        days = pd.date_range(first, periods=3).strftime("%Y-%m-%d")
        files = [f"{folder}/backtrack_{day}T00-00.nc" for day in days]
        parts = [xr.open_dataset(file).e_track for file in files]
        origins.append(xr.concat(parts, "time").sum("time"))

    # The same area and colours for both, from the published results
    published = origins[0]
    area = published.where(published > published.max() / 1000, drop=True)
    for ax, origin, name in zip(row, origins, ["published", "now"]):
        origin = origin.sel(latitude=area.latitude, longitude=area.longitude)
        origin.plot(ax=ax, vmin=0, vmax=area.quantile(0.98))
        ax.set_title(f"{event}, {name}")
figure.tight_layout()
figure.savefig("inspire.png")
