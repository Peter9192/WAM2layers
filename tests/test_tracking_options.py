"""Tests for options of the tracking, by comparing runs that should be equal."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from wam2layers import workflows
from wam2layers.config import Config
from wam2layers.preprocessing.shared import on_the_fly, prep_experiment
from wam2layers.tracking import simulation
from wam2layers.tracking.simulation import Simulation

CONFIG_FILE = Path("tests/test_data/config_rhine.yaml")
INPUT_DIR = Path("tests/test_data/verify_output/preprocessed_data")
INPUT_FILE = "2022-08-31_fluxes_storages.nc"
REGION_FILE = Path("tests/test_data/region_rhine.nc")


def track(output_folder: Path, **options) -> xr.DataArray:
    """Run the Rhine case with other options and return e_track at all output times."""
    config = yaml.safe_load(CONFIG_FILE.read_text())
    config["preprocessed_data_folder"] = str(INPUT_DIR)
    config["output_folder"] = str(output_folder)
    config.update(options)

    config_file = output_folder.with_suffix(".yaml")
    config_file.write_text(yaml.safe_dump(config))
    workflows.track(Config.from_yaml(config_file))
    return xr.open_mfdataset(
        str(output_folder / "backtrack_*.nc"),
        data_vars="minimal",
        coords="minimal",
        compat="override",
    ).e_track.load()


def test_moving_tagging_region(tmp_path):
    """A region that disappears is the same as a shorter tagging period."""
    region = xr.open_dataarray(REGION_FILE).drop_vars("time")
    times = xr.date_range("2022-08-31T00:00", "2022-08-31T23:00", freq="10min")
    moving_region = region.expand_dims(time=times)
    moving_region = moving_region.where(moving_region.time >= times[18 * 6], 0)
    moving_region.to_netcdf(tmp_path / "region.nc")

    expected = track(tmp_path / "short", tagging_start_date="2022-08-31T18:00")
    result = track(tmp_path / "moving", tagging_region=str(tmp_path / "region.nc"))

    assert expected.sum() > 0
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-20)


def test_periodic_boundary(tmp_path):
    """On a periodic grid, it should not matter at which longitude the data starts."""
    shift = {"longitude": 15}
    (tmp_path / "input").mkdir()
    for source, target in [
        (INPUT_DIR / INPUT_FILE, tmp_path / "input" / INPUT_FILE),
        (REGION_FILE, tmp_path / "region.nc"),
    ]:
        xr.open_dataset(source).roll(shift).to_netcdf(target)

    expected = track(tmp_path / "original", periodic_boundary=True)
    result = track(
        tmp_path / "shifted",
        periodic_boundary=True,
        preprocessed_data_folder=str(tmp_path / "input"),
        tagging_region=str(tmp_path / "region.nc"),
    )

    np.testing.assert_allclose(result, expected.roll(shift), rtol=1e-5, atol=1e-7)


def test_latitude_order(tmp_path):
    """With increasing latitude, moisture would move in the wrong direction."""
    ds = xr.open_dataset(INPUT_DIR / INPUT_FILE).sortby("latitude")
    ds.to_netcdf(tmp_path / INPUT_FILE)
    with pytest.raises(ValueError, match="latitude should be decreasing"):
        track(tmp_path / "output", preprocessed_data_folder=str(tmp_path))


def test_restart(tmp_path, caplog):
    """Tracking in two parts should give the same result as tracking in one go.

    Backward tracking starts at the end date, so the second part continues from
    halfway to the start of the day.
    """
    halfway = "2022-08-31T12:00"
    expected = track(tmp_path / "one_go")

    track(tmp_path / "two_parts", tracking_start_date=halfway)
    caplog.clear()
    with caplog.at_level("INFO"):
        result = track(tmp_path / "two_parts", tracking_end_date=halfway, restart=True)

    np.testing.assert_allclose(result, expected, rtol=1e-5)
    # All moisture should be accounted for, including what was tagged before the restart
    assert caplog.text.count("Tagging closure") == 2
    assert caplog.text.count("Tagging closure: 100.00%") == 2


def test_split_timestep(tmp_path, monkeypatch):
    """A timestep that is split in three is the same as three smaller timesteps."""
    expected = track(tmp_path / "small", timestep=200)
    not_split = track(tmp_path / "large", timestep=600)
    monkeypatch.setattr(Simulation, "substeps", lambda self, start, end: 3)
    result = track(tmp_path / "split", timestep=600)

    assert not np.allclose(not_split, expected, rtol=1e-3)
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-20)


def test_fixed_timestep(tmp_path, caplog):
    """A fixed timestep is never split, and gives a warning when it is too long."""
    caplog.set_level("INFO")
    split = track(tmp_path / "split", timestep=3600)
    assert "stability correction" not in caplog.text
    assert "Timesteps were split" in caplog.text

    caplog.clear()
    fixed = track(tmp_path / "fixed", timestep=3600, fixed_timestep=True)
    assert "Use a shorter timestep" in caplog.text
    assert "Timesteps were split" not in caplog.text
    assert not np.allclose(fixed, split, rtol=1e-3)


def test_max_substeps(tmp_path, monkeypatch, caplog):
    """Beyond the maximum number of parts, the fluxes are reduced instead."""
    fixed = track(tmp_path / "fixed", timestep=3600, fixed_timestep=True)
    monkeypatch.setattr(simulation, "MAX_SUBSTEPS", 1)
    capped = track(tmp_path / "capped", timestep=3600)

    assert "timesteps needed more than 1 parts" in caplog.text
    np.testing.assert_allclose(capped, fixed, rtol=1e-5, atol=1e-20)


@pytest.mark.parametrize("domain", [None, [0, 50, 10, 55]])
def test_on_the_fly(tmp_path, monkeypatch, domain):
    """Integrating the layers when needed gives exactly the same as preprocessing."""
    config = yaml.safe_load(CONFIG_FILE.read_text())
    config["preprocessed_data_folder"] = str(tmp_path / "preprocessed")
    (tmp_path / "preprocess.yaml").write_text(yaml.safe_dump(config))
    prep_experiment(tmp_path / "preprocess.yaml", "era5")

    options = {"tracking_domain": domain}
    preprocessed = {"preprocessed_data_folder": str(tmp_path / "preprocessed")}
    expected = track(tmp_path / "files", **options | preprocessed)

    # Without preprocessed files, so that the run can only use the raw data
    empty = {"preprocessed_data_folder": str(tmp_path / "empty")}

    def forcing(config):
        return on_the_fly(config, "era5")

    monkeypatch.setattr(workflows.io, "forcing_data", forcing)
    result = track(tmp_path / "on_the_fly", **options | empty)

    assert expected.sum() > 0
    np.testing.assert_array_equal(result, expected)
