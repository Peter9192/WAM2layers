"""Tests for the data in the figures. See test_workflow.py for how they look."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml
from matplotlib import pyplot as plt

from wam2layers.analysis.visualization import (
    _plot_input,
    _plot_output,
    get_projection,
    visualize_input_data,
)
from wam2layers.config import Config
from wam2layers.tracking.simulation import Simulation

CONFIG_FILE = Path("tests/test_data/config_rhine.yaml")
INPUT_DIR = Path("tests/test_data/verify_output/preprocessed_data")


@pytest.fixture
def config_file(tmp_path):
    """Track from 03:20 to 23:00, so the first and last output period are shorter."""
    config = yaml.safe_load(CONFIG_FILE.read_text())
    config["preprocessed_data_folder"] = str(INPUT_DIR)
    config["output_folder"] = str(tmp_path / "output")
    config["tracking_start_date"] = "2022-08-31T03:20"
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(config))
    return config_file


def data_in_figure(plot, config):
    ax = plt.figure().add_subplot(projection=get_projection())
    plot(config, ax)
    return ax.collections[0].get_array()


def test_input_figure(config_file):
    """The figure shows the rain in the region from 12:00 to 23:00."""
    region = xr.open_dataarray("tests/test_data/region_rhine.nc").drop_vars("time")
    ds = xr.open_dataset(INPUT_DIR / "2022-08-31_fluxes_storages.nc")
    expected = (ds.precip.isel(time=slice(12, 24)) * region * 3600).sum("time")

    result = data_in_figure(_plot_input, Config.from_yaml(config_file))
    np.testing.assert_allclose(result, expected, rtol=1e-5)

    visualize_input_data(config_file)
    assert (config_file.parent / "output/figures/input_event.png").exists()


def test_shorter_output_periods(config_file):
    """The output figure and the time bounds should be right for incomplete periods."""
    Simulation(Config.from_yaml(config_file)).run()
    files = sorted((config_file.parent / "output").glob("*.nc"))
    output = xr.open_mfdataset(files, combine="nested", concat_dim="time")

    hours = output.time_bnds.dt.hour + output.time_bnds.dt.minute / 60
    np.testing.assert_allclose(hours, [[6, 3 + 1 / 3], [12, 6], [18, 12], [23, 18]])

    result = data_in_figure(_plot_output, Config.from_yaml(config_file))
    np.testing.assert_allclose(result, output.e_track.sum("time"), rtol=1e-5)
