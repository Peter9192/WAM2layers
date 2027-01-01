# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers[viz,arco,cds]"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../..", editable = true }
# ///
"""Where did the rain of the floods of July 2021 come from, according to five reanalyses?

uv run examples/catchments.py eiffel_rivers
uv run examples/july-2021/compare_reanalyses.py

It downloads about 10 GB in total, and that can take a day. If it stops, start it again: it skips
what is there. You need an account for three of them, see `docs/userguide/preprocess.md` for
`era5`, and the top of `merra2.py` and `cerra.py`. Or remove those from the list.
"""

import logging
from pathlib import Path

from comparison import compare, describe_credit, plot_comparison

import wam2layers as wam
from wam2layers.datasets import arco_era5, cerra, era5, jra3q, merra2

logging.basicConfig(level=logging.INFO, format="%(message)s")

period = "2021-07-10", "2021-07-15"
box = (-10, 40, 20, 60)  # has to fit in CERRA, that only covers Europe
catchments = "eiffel_rivers.shp"  # seven shapes, that we use as one region
# The same for all: this part of the surface pressure, plus an offset in Pa. And only water
# vapour, because not all datasets have clouds
boundary = 0.72878581, 7438.803223
no_clouds = {"clouds": False}

# The script of each dataset, its own settings, and the timestep in seconds. That is so short that
# no water moves too far. CERRA has the smallest cells
datasets = {
    "ERA5 (CDS)": (era5, no_clouds, 120),  # on model levels
    "ERA5 (ARCO)": (arco_era5, no_clouds, 120),  # on pressure levels
    "MERRA-2": (merra2, {}, 120),
    "JRA-3Q": (jra3q, {}, 120),
    "CERRA": (cerra, {}, 30),
}

runs = {}
for name, (dataset, settings, timestep) in datasets.items():
    folder = f"data/{name}"
    dataset.download(*period, box=box, folder=folder)  # skips what is there
    wam_input = dataset.preprocess(
        *period, box=box, folder=folder, boundary=boundary, **settings
    )
    region = wam.load_region(catchments, wam_input)
    tags = wam.create_tags(region, wam_input, "2021-07-13", "2021-07-15")
    output = wam.track(wam_input, rain=tags, timestep=timestep)
    wam.write_output(output, f"output/{name}")
    runs[name] = output.assign(tagged_region=region)

print(compare(runs).to_string())  # a table, with a line for each run
fig, _ = plot_comparison(runs)  # the maps next to each other
fig.savefig("reanalyses.png", dpi=60)
Path("credit.txt").write_text(describe_credit(runs))  # show this with the figure
