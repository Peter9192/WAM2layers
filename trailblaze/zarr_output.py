"""Try zarr for output: one store per run, that can be read while the model runs."""

import tempfile
import time
from pathlib import Path

import numpy as np
import xarray as xr

from wam2layers.config import Config
from wam2layers.tracking import simulation

config = Config.from_yaml("tests/test_data/config_rhine.yaml")
config.preprocessed_data_folder = "tests/test_data/verify_output/preprocessed_data"
config.output_folder = folder = Path(tempfile.mkdtemp())
simulation.Simulation(config).run()
files = sorted(folder.glob("*.nc"))
expected = xr.concat([xr.open_dataset(f) for f in files], "time", data_vars="minimal")

store = folder / "output.zarr"


def write_zarr(output, t, config):
    ds = output.assign_coords(time=t).expand_dims("time")
    encoding = {"time": {"units": "seconds since 1900-01-01"}}
    if store.exists():
        ds.to_zarr(store, append_dim="time")
    else:
        ds.to_zarr(store, encoding=encoding)
    with xr.open_zarr(store) as so_far:  # as someone else would do meanwhile
        print("readable while running, number of times:", so_far.time.size)


simulation.write_output = write_zarr
start = time.perf_counter()
simulation.Simulation(config).run()
result = xr.open_zarr(store)
print("time decreases for backward tracking:", result.time.values)
result = result.sortby("time")
for name in ["e_track", "losses", "s_track_lower_restart"]:
    np.testing.assert_allclose(result[name], expected[name], rtol=1e-6)


def size(paths):
    return sum(f.stat().st_size for f in paths if f.is_file()) // 1000


print(
    f"netCDF {size(files)} kB in {len(files)} files, zarr {size(store.rglob('*'))} kB in {len(list(store.rglob('*')))} files"
)
