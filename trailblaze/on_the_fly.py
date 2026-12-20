"""Track without preprocessing first: calculate the two layers when they are needed."""

import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import xarray as xr

from wam2layers.config import Config
from wam2layers.preprocessing.shared import integrate_two_layers
from wam2layers.tracking import io
from wam2layers.tracking.simulation import Simulation

config = Config.from_yaml("tests/test_data/config_rhine.yaml")


def run(name, **options):
    for option, value in options.items():
        setattr(config, option, value)
    config.output_folder = Path(tempfile.mkdtemp())
    Simulation(config).run()
    files = str(config.output_folder / "*.nc")
    return xr.open_mfdataset(files).e_track.sum("time").load()


expected = run(
    "files", preprocessed_data_folder="tests/test_data/verify_output/preprocessed_data"
)

integrate = lru_cache(maxsize=4)(
    lambda t: integrate_two_layers(t, "ERA5", config).squeeze("time", drop=True)
)
variables = {
    "fluxes": ["fx_upper", "fx_lower", "fy_upper", "fy_lower", "evap", "precip"],
    "states": ["s_upper", "s_lower"],
}
io.load_slice = lambda t, subset, config: integrate(t)[variables[subset]].copy(
    deep=True
)
result = run("on the fly", preprocessed_data_folder=tempfile.mkdtemp())
assert expected.sum() > 0
print("largest difference", float(abs(result - expected).max() / expected.max()))
