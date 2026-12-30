"""Prepare ERA5 data on model levels for the tracking: water and transport in two layers.

The whole preprocessing in its simplest form, for the example with the data of our tests. Run it
from the root of the repository:

    uv run src/wam2layers/scripts/era5_model_levels.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.preprocessing import close_balance

FILES = "tests/test_data/era5/ERA5_2022-08-31{levtype}_{variable}.nc"
LEVELS = [20, 40, 60, 80, 90, 95, 100, 105, 110, 115, 120]
LEVELS += [123, 125, 128, 130, 131, 132, 133, 134, 135, 136, 137]
BOUNDARY = 111  # the lowest level in the upper layer
TABLE = Path(__file__).parent / "tableERA5model_to_pressure.csv"
OUTPUT = Path("output")

# Read humidity and wind on some levels, and surface pressure, rain and evaporation
on_levels = xr.Dataset()
for name in ["q", "u", "v"]:
    file = FILES.format(levtype="_ml", variable=name)
    on_levels[name] = xr.open_dataarray(file).sel(level=LEVELS)
for name in ["sp", "tp", "e"]:
    on_levels[name] = xr.open_dataarray(FILES.format(levtype="", variable=name))

# Rain and evaporation are totals over the hour before, in m. Evaporation is negative;
# positive values are dew, which we add to the rain. Now both are positive, in kg m-2 s-1
precip = 1000 * (on_levels.tp.clip(min=0) + on_levels.e.clip(min=0)) / 3600
evap = 1000 * -on_levels.e.clip(max=0) / 3600

# The pressure at the edges of the levels is a + b * surface pressure. The table has a and b for
# all 137 levels. We skip some levels, so our edges are halfway those that we use
ab = pd.read_csv(TABLE)[["a [Pa]", "b"]].values
centre = ((ab[1:] + ab[:-1]) / 2)[np.array(LEVELS) - 1]
ab = np.concatenate([ab[:1], (centre[1:] + centre[:-1]) / 2, ab[-1:]])
da, db = (xr.DataArray(x, {"level": LEVELS}) for x in np.diff(ab, axis=0).T)
thickness = da + db * on_levels.sp  # Pa

# The water on each level [kg m-2], and its transport with the wind [kg m-1 s-1]
water = on_levels.q * thickness / 9.80665
moving = xr.Dataset({"s": water, "fx": water * on_levels.u, "fy": water * on_levels.v})

# Add up the levels in each layer
lower = moving.sel(level=moving.level > BOUNDARY).sum("level")
upper = moving.sel(level=moving.level <= BOUNDARY).sum("level")
layers = xr.concat([lower, upper], pd.Index(["lower", "upper"], name="layer"))
layers = layers.assign(precip=precip, evap=evap)

# The wind is known at the start and end of each hour, so the mean of those is an estimate of the
# average. The first time has no start: NaN. Rain and evaporation are already averages
for name in ["fx", "fy"]:
    layers[name] = (layers[name] + layers[name].shift(time=1)) / 2

wam_input = close_balance(layers).transpose("time", "layer", ...)
OUTPUT.mkdir(exist_ok=True)
wam_input.to_netcdf(OUTPUT / "2022-08-31_fluxes_storages.nc")
