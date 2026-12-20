"""Track without preprocessing first: calculate the two layers when they are needed."""

import tempfile
from functools import lru_cache
from pathlib import Path

import xarray as xr

from wam2layers.config import Config
from wam2layers.preprocessing.shared import get_input_data, integrate_two_layers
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
    lambda t: integrate_two_layers(*get_input_data(t, config, "ERA5"), config).squeeze(
        "time", drop=True
    )
)
io.InputData.read = lambda self, t: integrate(t)
result = run("on the fly", preprocessed_data_folder=tempfile.mkdtemp())
assert expected.sum() > 0
print("largest difference", float(abs(result - expected).max() / expected.max()))
