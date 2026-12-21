"""Forcing stores: kept while tracking, used again, and checked against the config."""

from pathlib import Path

import pytest
import xarray as xr
import yaml

from wam2layers import workflows
from wam2layers.config import Config

CONFIG_FILE = Path("tests/test_data/config_rhine.yaml")
DAY = "2022-08-31_fluxes_storages.nc"


def config(tmp_path, **forcing) -> Config:
    settings = yaml.safe_load(CONFIG_FILE.read_text())
    settings["forcing_data"] = forcing
    settings["output_data"] = str(tmp_path / "output")
    return Config(**settings)


@pytest.fixture
def store(tmp_path):
    """A store, filled by tracking with the raw data."""
    workflows.track(config(tmp_path, store=str(tmp_path / "store")))
    return tmp_path / "store"


def test_tracking_fills_the_store(store, tmp_path):
    """A second run uses the store, and doesn't need the raw data."""
    assert (store / DAY).exists()
    assert not list(store.glob("*.tmp"))  # no half days
    expected = xr.open_dataset(tmp_path / "output/backtrack_2022-08-31T18-00.nc")

    again = config(tmp_path, store=str(store))
    again.raw_data.location = str(tmp_path / "missing/{variable}.nc")
    again.output_data = tmp_path / "again"
    workflows.track(again)

    result = xr.open_dataset(tmp_path / "again/backtrack_2022-08-31T18-00.nc")
    xr.testing.assert_equal(result.e_track, expected.e_track)


def test_store_with_other_settings(store, tmp_path):
    """A store made with other layers is an error, or a warning if asked."""
    other = config(tmp_path, source=str(store), level_layer_boundary=100)
    with pytest.raises(ValueError, match="level_layer_boundary: 111 in the store"):
        workflows.forcing_data(other)(other.tracking_start_date)

    other.strict_input_checks = False
    with pytest.warns(UserWarning, match="made with other settings"):
        workflows.forcing_data(other)(other.tracking_start_date)


def test_overwrite(store, tmp_path):
    """With overwrite, the store is made again with the new settings."""
    other = config(tmp_path, store=str(store), level_layer_boundary=100, overwrite=True)
    workflows.preprocess(other)
    reopened = config(tmp_path, source=str(store), level_layer_boundary=100)
    workflows.forcing_data(reopened)(reopened.tracking_start_date)  # no error


def test_config_from_output(store, tmp_path):
    """The output keeps the config, so that a run can be made again."""
    original = config(tmp_path, store=str(store))
    output = tmp_path / "output/backtrack_2022-08-31T18-00.nc"
    assert Config.from_output(output) == original
