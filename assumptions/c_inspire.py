"""C. How spread out are the origins in INSPIRE, and how much of that is numerical diffusion?

uv run assumptions/c_inspire.py models <folder>   # all methods, as they were published
uv run assumptions/c_inspire.py ours              # three days of each case, upwind and mc

INSPIRE (https://doi.org/10.1175/BAMS-D-25-0057.1) compared 14 methods for three cases of extreme rain.
For the first, <folder> has the code of that paper (combine_data.py) with its data. The second needs the input that
scripts/reproduce_inspire.py made.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from c_diffusion import advect_mc
from common import DATA, HERE, add_up, elsewhere, track_interval

from wam2layers.utils.grid import get_cell_sizes, select_domain

CASES = {
    "Pakistan": (
        "2022-08-22",
        "Mask_PakistanFlood_box_lon-180to180.nc",
        (20, 0, 120, 50),
    ),
    "Australia": (
        "2022-02-26",
        "mask_australia_box_lon-180to180.nc",
        (110, -60, 180, 10),
    ),
    "Scotland": ("2023-10-06", "mask_scotland_box_lon-180to180.nc", (-80, 20, 30, 75)),
}


def half_area(mm, latitude):
    """Return the area of the fewest cells with half of the water together [1000 km²]."""
    grid = xr.Dataset(coords={"latitude": latitude, "longitude": [0, 0.25]})
    area = np.broadcast_to(get_cell_sizes(grid)[0], mm.shape).flatten()
    mm = np.maximum(np.nan_to_num(mm), 0).flatten()
    order = np.argsort(-mm)
    kg = (mm * area)[order].cumsum()
    return area[order][kg <= kg[-1] / 2].sum() / 1e9


def models(folder):
    sys.path.insert(0, folder)
    import combine_data

    table = {}
    for case in CASES:
        data = combine_data.read_data(Path(folder) / "data", case)
        for name, field in data.items():
            field = field.squeeze().transpose("lat", "lon")
            table.setdefault(name, {})[case] = half_area(field.values, field.lat.values)
    table = pd.DataFrame(table).T.round(0)
    print(table.to_string())
    table.to_csv(HERE / "inspire_spread.csv")


def ours():
    for case, (first, mask, box) in CASES.items():
        folder = DATA.parent / "data-inspire"
        region = xr.open_dataset(folder / f"Data4TU/{case}/{mask}").mask.squeeze(
            drop=True
        )
        region = region.rename(lat="latitude", lon="longitude")
        found, results = {}, {}
        for name, advect in [("upwind", None), ("mc", advect_mc)]:
            tracked, totals = 0, {}
            for day in pd.date_range(first, periods=3)[::-1]:
                data = xr.open_dataset(folder / case / f"wam_input_{day:%Y-%m-%d}.nc")
                data = select_domain(
                    data[["s", "fx", "fy", "fz", "precip", "evap"]], box
                )
                tag = region.sel(
                    latitude=data.latitude, longitude=data.longitude
                ).values
                for i in range(24, 0, -1):
                    tracked, amounts = track_interval(
                        data.isel(time=[i - 1, i]).load(),
                        tracked + np.zeros(data.s.shape[1:]),
                        tag,
                        backward=True,
                        advect=advect,
                    )
                    add_up(totals, amounts)
            area = get_cell_sizes(data)[0]
            found[name] = totals["found"].sum(axis=0)
            results[name] = {
                "found (%)": 100 * found[name].sum() / totals["tagged"].sum(),
                "area with half of it (1000 km2)": half_area(
                    found[name] / area, data.latitude.values
                ),
                "elsewhere (%)": elsewhere(found[name], found["upwind"]),
            }
        print(case)
        print(pd.DataFrame(results).T.round(2).to_string(), flush=True)


if __name__ == "__main__":
    models(sys.argv[2]) if sys.argv[1] == "models" else ours()
