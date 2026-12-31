# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers[viz,arco,cds]"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "..", editable = true }
# ///
"""Where did the rain of the floods of July 2021 come from, according to five reanalyses?

uv run scripts/eiffel_rivers.py eiffel_rivers.shp
uv run scripts/compare_reanalyses.py

It downloads about 10 GB in total, and that can take a day. If it stops, start it again: it skips
what is there. You need an account for three of them, see the top of `era5.py`, `merra2.py` and
`cerra.py` in src/wam2layers/datasets. Or remove those from the list.
"""

import logging

import wam2layers as wam
from wam2layers.datasets import arco_era5, cerra, era5, jra3q, merra2

logging.basicConfig(level=logging.INFO, format="%(message)s")

period = "2021-07-10", "2021-07-15"
box = (-10, 40, 20, 60)  # has to fit in CERRA, that only covers Europe
catchments = "eiffel_rivers.shp"  # seven shapes, that we use as one region

datasets = {
    "ERA5 (CDS)": era5,  # on model levels
    "ERA5 (ARCO)": arco_era5,  # on pressure levels
    "MERRA-2": merra2,
    "JRA-3Q": jra3q,
    "CERRA": cerra,
}

runs = {}
for name, dataset in datasets.items():
    dataset.download(*period, box=box, folder=f"data/{name}")  # skips what is there
    wam_input = dataset.preprocess(*period, box=box, folder=f"data/{name}")

    region = wam.load_region(catchments, wam_input)
    tags = wam.create_tags(region, wam_input, "2021-07-13", "2021-07-15")
    # In seconds, so short that no water moves too far. CERRA has the smallest cells
    timestep = 30 if name == "CERRA" else 120
    runs[name] = wam.track(wam_input, rain=tags, timestep=timestep)
    wam.write_output(runs[name], f"output/{name}")

print(wam.compare(runs).to_string())  # a table, with a line for each run
fig, _ = wam.plot_comparison(runs)  # the maps next to each other
fig.savefig("reanalyses.png", dpi=200)
