"""Prepare ERA5 data on pressure levels for the tracking: water and wind in two layers.

The whole preprocessing in its simplest form, for the example with the data of our tests. Run it
from the root of the repository:

    uv run src/wam2layers/scripts/era5_pressure_levels.py
"""

from pathlib import Path

import numpy as np
import xarray as xr

FILES = "tests/test_data/era5_pl/ERA5_2020-01-01{levtype}_{variable}.nc"
# The boundary between the layers is at this factor times the surface pressure, plus an offset [Pa]
BOUNDARY = (0.72878581, 7438.803223)
OUTPUT = Path("output")

# Read humidity and wind on all levels, and everything at the surface
on_levels = xr.Dataset()
for name in ["q", "u", "v"]:
    on_levels[name] = xr.open_dataarray(FILES.format(levtype="_pl", variable=name))
for name in ["sp", "d2m", "u10", "v10", "tcw", "tp", "e"]:
    on_levels[name] = xr.open_dataarray(FILES.format(levtype="", variable=name))
on_levels["level"] = on_levels.level.astype("float32") * 100  # hPa to Pa

# Rain and evaporation are totals over the hour before, in m. Evaporation is negative;
# positive values are dew, which we add to the rain. Now both are positive, in kg m-2 s-1
precip = 1000 * (on_levels.tp.clip(min=0) + on_levels.e.clip(min=0)) / 3600
evap = 1000 * -on_levels.e.clip(max=0) / 3600

# The surface has the dew point [K] instead of the humidity: Teten's formula, as in the IFS
celsius = on_levels.d2m - 273.15
vapour = 611.21 * np.exp(17.502 * celsius / (celsius + 240.96))  # Pa
ratio = 287.0597 / 461.5250  # gas constants of dry air and water vapour
q_surface = ratio * vapour / (on_levels.sp - (1 - ratio) * vapour)  # kg kg-1

# The old code rounded these pressures down to whole pascals
surface = xr.Dataset({"u": on_levels.u10, "v": on_levels.v10, "q": q_surface})
surface["p"] = np.floor(on_levels.sp)
factor, offset = BOUNDARY
boundary = np.floor(factor * on_levels.sp + offset)

# Add the top of the atmosphere (no water, same wind as the highest level) and the surface.
# Levels below the surface get the values at the surface, so they have no thickness
levels = on_levels[["u", "v", "q"]].sortby("level")  # from the top down
points = levels.assign(p=levels.level).where(levels.level < surface.p, surface)
top = levels.isel(level=0, drop=True).assign(p=0 * surface.p)
top["q"] = 0 * top.q
points = xr.concat([top, points.drop_vars("level"), surface], "level")

# Between two points, all values are a straight line. Each layer has a part of that line
above, below = points.isel(level=slice(None, -1)), points.isel(level=slice(1, None))
layers = {}
for layer, bottom, ceiling in [("lower", surface.p, boundary), ("upper", boundary, 0)]:
    p0, p1 = above.p.clip(ceiling, bottom), below.p.clip(ceiling, bottom)
    position = ((p0 + p1) / 2 - above.p) / (below.p - above.p)  # of the middle
    position = position.where(below.p > above.p, 0)  # below the surface
    q, u, v = (above[x] + (below[x] - above[x]) * position for x in ["q", "u", "v"])
    # The water [kg m-2], and its transport with the wind [kg m-1 s-1]
    water = q * (p1 - p0) / 9.80665
    moving = xr.Dataset({"s": water, "fx": water * u, "fy": water * v})
    layers[layer] = moving.sum("level")

# Liquid water and ice are not in the humidity. Add them in proportion to the water vapour
correction = on_levels.tcw / (layers["lower"].s + layers["upper"].s)

wam_input = xr.Dataset({"precip": precip, "evap": evap})
for layer in ["lower", "upper"]:
    for name in ["s", "fx", "fy"]:
        wam_input[f"{name}_{layer}"] = layers[layer][name] * correction
wam_input = wam_input.transpose("time", "latitude", "longitude").astype("float32")
OUTPUT.mkdir(exist_ok=True)
wam_input.to_netcdf(OUTPUT / "2020-01-01_fluxes_storages.nc")
