"""Tests for the data in the figures. See test_workflow.py for how they look."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from wam2layers.analysis.visualization import (
    plot_input,
    plot_output,
    visualize_both,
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


def test_input_figure(config_file):
    """The figure shows the rain in the region from 12:00 to 23:00."""
    region = xr.open_dataarray("tests/test_data/region_rhine.nc").drop_vars("time")
    ds = xr.open_dataset(INPUT_DIR / "2022-08-31_fluxes_storages.nc")
    expected = (ds.precip.isel(time=slice(12, 24)) * region * 3600).sum("time")

    result = plot_input(Config.from_yaml(config_file)).collections[0].get_array()
    np.testing.assert_allclose(result, expected, rtol=1e-5)


def test_shorter_output_periods(config_file):
    """The output figure and the time bounds should be right for incomplete periods."""
    Simulation(Config.from_yaml(config_file)).run()
    files = sorted((config_file.parent / "output").glob("*.nc"))
    output = xr.open_mfdataset(files, combine="nested", concat_dim="time")

    hours = output.time_bnds.dt.hour + output.time_bnds.dt.minute / 60
    np.testing.assert_allclose(hours, [[6, 3 + 1 / 3], [12, 6], [18, 12], [23, 18]])

    result = plot_output(Config.from_yaml(config_file)).collections[0].get_array()
    np.testing.assert_allclose(result, output.e_track.sum("time"), rtol=1e-5)

    visualize_both(config_file)
    assert (config_file.parent / "output/figures/summary_subplots.png").exists()


def test_animation(config_file, tmp_path):
    """One frame every 6 hours, and no output files."""
    from PIL import Image

    from wam2layers.analysis.animation import animate

    config = Config.from_yaml(config_file)
    animate(config, tmp_path / "movie.gif", every="6h")

    movie = Image.open(tmp_path / "movie.gif")
    assert movie.n_frames == 4  # from 23:00 back: 17:00, 11:00, 05:00 and 03:20
    assert not (tmp_path / "output").exists()  # no output files
