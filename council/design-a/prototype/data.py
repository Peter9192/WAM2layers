"""Weather for the prototype: the stored two layers, and ERA5 on model levels."""
import csv
from pathlib import Path
import numpy as np
import xarray as xr

BASE = Path(__file__).resolve().parents[3] / "base"
DATA = BASE / "tests/test_data"
DAY = DATA / "verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
G = 9.80665


def two_layers(paths=DAY):
    """The stored forcing, as weather: layer 0 is the lower one."""
    old = xr.open_mfdataset(paths) if isinstance(paths, list) else xr.open_dataset(paths)
    both = lambda name: xr.concat([old[f"{name}_lower"], old[f"{name}_upper"]], "layer")
    return xr.Dataset({"water": both("s"), "east": both("fx"), "north": both("fy"),
                       "rain": old.precip, "evaporation": old.evap})


def era5(folder=DATA / "era5", day="2022-08-31"):
    """ERA5 as weather with one layer per model level, bottom level first, and `bottom`: the
    pressure at the bottom of each level as part of the surface pressure."""
    get = lambda n: xr.open_dataarray(f"{folder}/ERA5_{day}_{n}.nc").load()
    q, u, v, sp, tp, e = (get(n) for n in ("ml_q", "ml_u", "ml_v", "sp", "tp", "e"))
    rows = list(csv.DictReader(open(Path(__file__).with_name("era5_levels.csv"))))
    def edges(name):
        x = np.array([float(r[name]) for r in rows]); mid = (x[1:] + x[:-1]) / 2
        mid = mid[q.level.values - 1]
        return xr.DataArray(np.r_[x[0], (mid[1:] + mid[:-1]) / 2, x[-1]], dims="side")
    p = edges("a [Pa]") + edges("b") * sp
    top, bottom = (p.isel(side=s).rename(side="level").assign_coords(level=q.level)
                   for s in (slice(None, -1), slice(1, None)))
    water = q.clip(0) * (bottom - top) / G
    levels = xr.Dataset({"water": water, "east": u * water, "north": v * water})
    levels = levels.assign_coords(bottom=bottom / sp, top=top / sp)
    flux = 1000 / 3600
    levels["rain"] = (tp.clip(0) + e.clip(0)) * flux
    levels["evaporation"] = -e.clip(None, 0) * flux
    return levels.isel(level=slice(None, None, -1)).rename(level="layer")


def merge(weather, sides):
    """Fewer layers: `sides` are the pressures between them, as part of the surface pressure."""
    sides, new = [1, *sides, 0], []
    dp = weather.bottom - weather.top
    for below, above in zip(sides[:-1], sides[1:]):
        part = (np.minimum(weather.bottom, below) - np.maximum(weather.top, above)).clip(0) / dp
        new.append((weather[["water", "east", "north"]] * part).sum("layer"))
    return xr.concat(new, "layer").assign(rain=weather.rain, evaporation=weather.evaporation)
