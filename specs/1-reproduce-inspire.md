# 1. Reproduce INSPIRE

*Do we still get the results that we published? This is the baseline that has to keep working.*

```python
import shutil
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import matplotlib.pyplot as plt
import pandas as pd
import wam2layers as wam
import xarray as xr
from wam2layers.datasets import era5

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
            era5.download(*period, box=(-180, -80, 180, 80), folder="raw")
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
```

**Why this one.** INSPIRE ([Benedict et al., 2026](https://doi.org/10.1175/BAMS-D-25-0057.1)) compared 14 methods for three cases of extreme rain. WAM2layers was one of them, with version 3.2.1. [The archive](https://doi.org/10.4121/0fb9c4e7-5596-4fec-9390-6da856bc3ba5) (CC BY 4.0) has our own output for each day, so three days are enough to see if we still get the same. It is also how people really use the model: almost the whole globe, on model levels, in three stages with files in between.

## Done when

1. The script runs as written. If it stops, it continues with the first day that isn't preprocessed yet.
2. The figure shows the published and the new results next to each other, and they look the same. The PR has the figure.
3. The largest differences are explained: a short table with their cause, such as an error that we fixed, and the effect.
4. The raw files of only one day are on the disk at any time, and a run needs less than 6 GB of memory.
5. The original config files of INSPIRE also still work with the command line, after changing only the folders and dates. Settings that no longer exist give a warning.
6. The files have all settings, and the credit for ERA5. See points 10 and 11 of [workflow 2](2-several-reanalyses.md). The figure in the docs has the credit for INSPIRE.

## How far are we

Tried on 31 December 2026: the last block of the script, with the published files in both columns. The rest was not run yet.

- The three events used ERA5 on 22 model levels, every hour, between 80° S and 80° N, with steps of 360 seconds and `kvf: 3`. Those are the levels of the Eiffel example.
- **The regions work with a few lines of xarray.** `load_region` can't read these files: they call the coordinates `lat` and `lon`, and have other variables. In the published results, exactly the cells inside the mask are tagged.
- **Space** (estimates): 3 GB of original files at any time, 28 GB to download in total, and 5 GB of preprocessed files.
- **Three days are not the figures of the paper.** After three days, only 6 to 15% of the tagged rain is found, against 96 to 98% in the whole period (38 to 50 days). So we compare with the published files of the same three days.
- Version 3.2.1 counted clouds, and had the boundary between the layers at model level 111. Workflow 2 uses other defaults, so the script sets both.
- **We expect differences**, because we fixed errors since version 3.2.1. `CHANGELOG.md` has the list.
- `write_output` was made for output with input from `read_input`. It may not work yet for input that is opened with xarray.

## Decided (Peter, 31 December 2026)

- All three events, three days each. For the whole period, change the dates.
- Download a day, preprocess it, and remove the original.
- ERA5 on model levels from the Climate Data Store, as in INSPIRE. If that is much too slow, ARCO-ERA5. Then the levels differ too, and the results will be less alike.
- The regions come from the archive. WAM2layers doesn't store them.
- The comparison is a few lines in the script, not a function of the package.
- Output goes to disk after each day, and the analysis is apart.

## Steps

One PR, with everything above. It needs `download` and `preprocess` for ERA5, from step 3 of [workflow 2](2-several-reanalyses.md).

## Not in this spec

The other 13 methods, and the figures of the paper.
