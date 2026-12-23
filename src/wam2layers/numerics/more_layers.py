"""Divide the ERA5 model levels over more than two layers, to test the two-layer assumption."""

from pathlib import Path

import numpy as np
import xarray as xr

from wam2layers.numerics.case import Case
from wam2layers.preprocessing.era5 import get_dp_modellevels

G = 9.80665
# Last model level of each layer except the lowest. 111 is the boundary of main, and is in all of
# them, so that more layers are a refinement of fewer.
BOUNDARIES = {1: [], 2: [111], 4: [101, 111, 121], 8: [96, 101, 106, 111, 116, 121, 129]}


def with_layers(case: Case, folder, boundaries, days, template="ERA5_{day}{kind}_{name}.nc"):
    """Replace states and fluxes of the case with those for other layers, from the raw ERA5 data."""
    n = len(boundaries) + 1
    shape = (len(case.evap), n) + case.tag.shape
    new = {name: np.empty(shape, dtype="f4") for name in ("s", "fx", "fy")}
    position = 0
    for day in days:
        opened = {
            name: xr.open_dataarray(
                Path(folder) / template.format(day=day, kind="_ml" if name in "quv" else "", name=name)
            )
            for name in ("q", "u", "v", "sp", "tcw")
        }
        levels = opened["q"].level.values
        layer = np.searchsorted(boundaries, levels)  # level > boundary: next layer
        for hour in range(opened["q"].time.size):
            if position == shape[0]:
                break
            now = {name: x.isel(time=hour).load() for name, x in opened.items()}
            dp = get_dp_modellevels(now["sp"], list(levels)).transpose(*now["q"].dims).values
            water = now["q"].values * dp / G
            water *= now["tcw"].values / water.sum(axis=0)
            for name, factor in (("s", 1.0), ("fx", now["u"].values), ("fy", now["v"].values)):
                values = water * factor
                for k in range(n):
                    new[name][position, k] = values[layer == k].sum(axis=0)
            position += 1
        for x in opened.values():
            x.close()
    assert position == shape[0], f"{position} times in the raw data, {shape[0]} expected"
    return case.but(**new)
