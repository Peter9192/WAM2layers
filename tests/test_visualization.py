"""Tests for the data in the figures. See test_workflow.py for how they look."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml
from matplotlib import pyplot as plt

from wam2layers.analysis.visualization import (
    _plot_input,
    get_projection,
    visualize_input_data,
)
from wam2layers.config import Config

CONFIG_FILE = Path("tests/test_data/config_rhine.yaml")
INPUT_DIR = Path("tests/test_data/verify_output/preprocessed_data")


@pytest.fixture
def config_file(tmp_path):
    """Use the reference data as input, and write figures to a temporary folder."""
    config = yaml.safe_load(CONFIG_FILE.read_text())
    config["preprocessed_data_folder"] = str(INPUT_DIR)
    config["output_folder"] = str(tmp_path / "output")
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(config))
    return config_file


def test_input_figure(config_file):
    """The figure shows the rain in the region from 12:00 to 23:00."""
    region = xr.open_dataarray("tests/test_data/region_rhine.nc").drop_vars("time")
    ds = xr.open_dataset(INPUT_DIR / "2022-08-31_fluxes_storages.nc")
    expected = (ds.precip.isel(time=slice(12, 24)) * region * 3600).sum("time")

    ax = plt.figure().add_subplot(projection=get_projection())
    _plot_input(Config.from_yaml(config_file), ax)
    result = ax.collections[0].get_array()
    np.testing.assert_allclose(result, expected, rtol=1e-5)

    visualize_input_data(config_file)
    assert (config_file.parent / "output/figures/input_event.png").exists()
