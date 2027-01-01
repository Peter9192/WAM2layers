"""Download four days of ERA5 on all levels with water, for both cases at once.

The files in the cloud (ARCO-ERA5) have the whole world: 18 levels and one hour in each file, of about 55 MB.
So these four days are 49 GB of downloads, and 4 GB on disk. To stay below 50 GB:
- we use the same days for the Eifel and West Africa, because both are in the same files
- we skip levels 1 to 72, above 184 hPa. `d_levels.py africa check` shows how little water that is
- levels 73 to 90 (184 to 391 hPa) are only read every 6 hours, and interpolated in time

uv run --extra arco assumptions/get_data.py ../data-stress/all-levels

The data is ERA5 of the Copernicus Climate Change Service, from the cloud of Google:
https://github.com/google-research/arco-era5. No account needed.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numcodecs
import numpy as np
import pandas as pd
import requests
import xarray as xr

CLOUD = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar"
PROFILES = f"{CLOUD}/model-level-1h-0p25deg.zarr-v1"
SURFACE = f"{CLOUD}/full_37-1h-0p25deg-chunk-1.zarr-v3"
LAND_AND_SEA = {
    "sp": "surface_pressure",
    "tp": "total_precipitation",
    "e": "evaporation",
    "tcwv": "total_column_water_vapour",
    "blh": "boundary_layer_height",
}
TRANSPORT = {  # calculated by ECMWF, from all levels
    "viwve": "vertical_integral_of_eastward_water_vapour_flux",
    "viwvn": "vertical_integral_of_northward_water_vapour_flux",
}
WINDS = {
    "q": "specific_humidity",
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
}
LEVELS = np.arange(73, 138)
PARTS = {4: slice(0, 18), 5: slice(18, 36), 6: slice(36, 54), 7: slice(54, 65)}
LATITUDE, LONGITUDE = np.arange(60, -0.1, -0.25), np.arange(-50, 40.1, 0.25)
ROWS, COLUMNS = ((90 - LATITUDE) * 4).astype(int), (LONGITUDE % 360 * 4).astype(int)
START, END = "2021-07-11T00", "2021-07-15T00"
LIMIT = 49.5e9  # bytes. A larger download needs approval

folder = Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
hours = pd.date_range(START, END, freq="h")


def count(size=0):
    """Add to the total of everything that we downloaded, also in earlier attempts."""
    file = folder / "bytes.txt"
    total = size + (int(file.read_text()) if file.exists() else 0)
    file.write_text(str(total))
    return total


def get(url):
    """Return the decompressed content of a file in the cloud."""
    for _ in range(5):
        try:
            answer = requests.get(url, timeout=120)
            answer.raise_for_status()
            return answer.content
        except requests.RequestException as error:
            print("trying again:", error, flush=True)
    raise RuntimeError(f"Can't read {url}")


def crop(data):
    """Return our part of a map of the world, for one or more levels."""
    world = np.frombuffer(numcodecs.blosc.decompress(data), "float32")
    world = world.reshape(-1, 721, 1440)
    return world[:, ROWS][:, :, COLUMNS]


def read(root, variable, time, parts):
    """Return the levels in some files for one hour, and add up what we downloaded."""
    number = int((time - pd.Timestamp("1900-01-01")).total_seconds() / 3600)
    urls = [f"{root}/{variable}/{number}.{part}0.0" for part in parts]
    with ThreadPoolExecutor(3) as pool:
        files = list(pool.map(get, urls))
    if count(sum(len(file) for file in files)) > LIMIT:
        raise SystemExit("Stopped, because this would be too much to download")
    return np.concatenate([crop(file) for file in files])


def write(file, name, times, values, levels=None):
    """Write one variable, with the names that era5.py expects."""
    coords = {"valid_time": times, "latitude": LATITUDE, "longitude": LONGITUDE}
    dims = ["valid_time", "latitude", "longitude"]
    if levels is not None:
        coords["model_level"] = levels
        dims.insert(1, "model_level")
    data = xr.DataArray(values, coords, dims, name)
    settings = {"zlib": True, "complevel": 1, "shuffle": True}
    settings["chunksizes"] = (1, *values.shape[1:])  # we read one hour at a time
    data.to_netcdf(f"{file}.part", encoding={name: settings})
    Path(f"{file}.part").rename(file)
    print(f"{file}, {count() / 1e9:.1f} GB downloaded", flush=True)


# At the surface, with a file for each day
for day, (short, name) in product(hours.normalize().unique(), LAND_AND_SEA.items()):
    file = folder / f"ERA5_{day:%Y-%m-%d}_{short}.nc"
    if not file.exists():
        times = hours[hours.normalize() == day]
        maps = [read(SURFACE, name, time, [""])[0] for time in times]
        write(file, short, times, np.stack(maps))
for short, name in TRANSPORT.items():
    file = folder / f"ERA5_{short}.nc"
    if not file.exists():
        maps = [read(SURFACE, name, time, [""])[0] for time in hours[::6]]
        write(file, short, hours[::6], np.stack(maps))

# The profiles. First the levels high up, every 6 hours
for short, name in WINDS.items():
    file = folder / f"ERA5_{short}_high.nc"
    if not file.exists():
        maps = [read(PROFILES, name, time, ["4."]) for time in hours[::6]]
        write(file, short, hours[::6], np.stack(maps), LEVELS[PARTS[4]])
for day, (short, name) in product(hours.normalize().unique(), WINDS.items()):
    file = folder / f"ERA5_{day:%Y-%m-%d}_ml_{short}.nc"
    if not file.exists():
        times = hours[hours.normalize() == day]
        values = np.empty((len(times), 65, len(LATITUDE), len(LONGITUDE)), "float32")
        high = xr.open_dataarray(folder / f"ERA5_{short}_high.nc")
        for i, time in enumerate(times):
            values[i, :18] = high.interp(valid_time=time).values
            low = read(PROFILES, name, time, ["5.", "6.", "7."])
            values[i, 18:] = low[:47]  # the last file is not full
        assert np.isfinite(values).all()
        write(file, short, times, values, LEVELS)

# The vertical wind near the boundary between the layers, for one night
file = folder / "ERA5_w.nc"
if not file.exists():
    times = pd.date_range("2021-07-13T02", "2021-07-13T12", freq="h")
    maps = [read(PROFILES, "vertical_velocity", time, ["6."]) for time in times]
    write(file, "w", times, np.stack(maps), LEVELS[PARTS[6]])
