"""What happens if latitude increases in the preprocessed data, as in CMIP6?

The physics doesn't depend on the order in the file, so the results should be equal.
"""

import tempfile
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

from wam2layers.tracking.backtrack import run_experiment

tmp = Path(tempfile.mkdtemp())
data = Path("tests/test_data/verify_output/preprocessed_data")
file = "2022-08-31_fluxes_storages.nc"
region = "tests/test_data/region_rhine.nc"


def track(name, flip_data, flip_region):
    folder = tmp / name
    folder.mkdir()
    order = dict(ascending=True)
    ds, mask = xr.open_dataset(data / file), xr.open_dataset(region)
    (ds.sortby("latitude", **order) if flip_data else ds).to_netcdf(folder / file)
    (mask.sortby("latitude", **order) if flip_region else mask).to_netcdf(
        folder / "region.nc"
    )
    config = yaml.safe_load(Path("tests/test_data/config_rhine.yaml").read_text())
    config["preprocessed_data_folder"] = str(folder)
    config["output_folder"] = str(folder / "out")
    config["tagging_region"] = str(folder / "region.nc")
    (folder / "c.yaml").write_text(yaml.safe_dump(config))
    run_experiment(str(folder / "c.yaml"))
    out = xr.open_mfdataset(str(folder / "out/*.nc"))
    return out[["e_track", "tagged_precip"]].sum("time").sortby("latitude").load()


def centre(x):
    return float((x * x.latitude).sum() / x.sum())


normal = track("normal", False, False)
for name, options in {
    "data and region south to north": (True, True),
    "only region south to north": (False, True),
}.items():
    result = track(name, *options)
    corr = np.corrcoef(result.e_track.values.ravel(), normal.e_track.values.ravel())
    print(f"{name}: correlation of e_track with correct result {corr[0, 1]:.2f}")
    print(
        f"  mean latitude of sources {centre(result.e_track):.2f}, correct {centre(normal.e_track):.2f}"
    )
    print(
        f"  mean latitude of tagged rain {centre(result.tagged_precip):.2f}, correct {centre(normal.tagged_precip):.2f}"
    )
    print(
        f"  total e_track relative to correct {float(result.e_track.sum() / normal.e_track.sum()):.2f}"
    )
