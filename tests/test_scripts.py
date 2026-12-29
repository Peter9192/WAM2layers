"""Test the scripts that prepare a dataset for the tracking."""

import subprocess
import sys

import pytest
import xarray as xr

from wam2layers.config import Config
from wam2layers.preprocessing.shared import prep_experiment
from wam2layers.scripts import era5_model_levels


def preprocess(config_file, folder):
    """Preprocess with the command line, and return the folder with the results."""
    config = Config.from_yaml(config_file)
    config.preprocessed_data_folder = folder / "command_line"
    config.output_folder = folder / "output"
    config.to_file(folder / "config.yaml")
    prep_experiment(folder / "config.yaml", "ERA5")
    return folder / "command_line"


def test_same_files_as_command_line(tmp_path):
    expected = preprocess("tests/test_data/config_rhine.yaml", tmp_path)
    files = "tests/test_data/era5/" + era5_model_levels.FILES
    times = ["2022-08-31", "2022-08-31T23:00"]
    arguments = [*times, "--files", files, "--output", str(tmp_path / "script")]

    subprocess.run([sys.executable, era5_model_levels.__file__, *arguments], check=True)

    name = "2022-08-31_fluxes_storages.nc"
    result = xr.load_dataset(tmp_path / "script" / name)
    xr.testing.assert_identical(
        result.drop_attrs(), xr.load_dataset(expected / name).drop_attrs()
    )


def test_download_is_not_available_yet():
    with pytest.raises(NotImplementedError, match="download_era5_ml.py"):
        era5_model_levels.download("2021-07-01", "2021-07-02")
