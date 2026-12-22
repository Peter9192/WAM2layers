"""Forcing stores: kept while tracking, used again, and checked against the config."""

from pathlib import Path

import pandas as pd
import pytest
import xarray as xr
import yaml

from wam2layers import forcing, stores
from wam2layers.config import Config
from wam2layers.output import open_folder as open_output
from wam2layers.track import run as run_tracking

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
    run_tracking(config(tmp_path, store=str(tmp_path / "store")))
    return tmp_path / "store"


def test_tracking_fills_the_store(store, tmp_path):
    """A second run uses the store, and doesn't need the raw data."""
    assert (store / DAY).exists()
    assert not list(store.glob("*.tmp"))  # no half days
    expected = xr.open_dataset(tmp_path / "output/backtrack_2022-08-31T18-00.nc")

    again = config(tmp_path, store=str(store))
    again.raw_data.location = str(tmp_path / "missing/{variable}.nc")
    again.output_data = tmp_path / "again"
    run_tracking(again)

    result = xr.open_dataset(tmp_path / "again/backtrack_2022-08-31T18-00.nc")
    xr.testing.assert_equal(result.e_track, expected.e_track)


def test_store_with_other_settings(store, tmp_path):
    """A store made with other layers is an error, or a warning if asked."""
    other = config(tmp_path, source=str(store), level_layer_boundary=100)
    with pytest.raises(ValueError, match="level_layer_boundary: 111 in the store"):
        forcing.from_config(other).at(other.tracking_start_date)

    other.strict_input_checks = False
    with pytest.warns(UserWarning, match="made with other settings"):
        forcing.from_config(other).at(other.tracking_start_date)


def test_overwrite(store, tmp_path):
    """With overwrite, the store is made again with the new settings."""
    other = config(tmp_path, store=str(store), level_layer_boundary=100, overwrite=True)
    forcing.preprocess(other)
    reopened = config(tmp_path, source=str(store), level_layer_boundary=100)
    forcing.from_config(reopened).at(reopened.tracking_start_date)  # no error


def test_config_from_output(store, tmp_path):
    """The output keeps the config, so that a run can be made again."""
    original = config(tmp_path, store=str(store))
    output = tmp_path / "output/backtrack_2022-08-31T18-00.nc"
    assert Config.from_output(output) == original


def test_open_folder_without_config(store):
    """A store says how it was made, so it opens without a config."""
    data = forcing.open_folder(store)
    assert data.input_frequency == "1h"
    t0 = Config.from_yaml(CONFIG_FILE).tracking_start_date
    t1 = t0 + (data.input_times(t0 + pd.Timedelta("1min"))[1] - t0)
    halfway = data.at(t0 + (t1 - t0) / 2)
    expected = (data.at(t0) + data.at(t1)) / 2
    xr.testing.assert_allclose(halfway, expected, rtol=1e-5, atol=1e-3)
    assert not halfway.equals(data.at(t0))  # it does interpolate


def test_output_folder(store, tmp_path):
    """Output in a folder reads back as written, by time or all in order."""
    output = open_output(tmp_path / "output", "backtrack")
    times = [t for t, _ in output]
    assert times == sorted(times) and len(times) > 1
    expected = stores.open_file(tmp_path / "output/backtrack_2022-08-31T18-00.nc")
    xr.testing.assert_equal(output.at(times[-1]), expected.load())
