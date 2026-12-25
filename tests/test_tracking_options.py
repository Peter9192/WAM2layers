"""Tests for options of the tracking, by comparing runs that should be equal."""

from pathlib import Path

import numpy as np
import xarray as xr
import yaml

from wam2layers.tracking import io
from wam2layers.tracking.backtrack import run_experiment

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
    run_experiment(str(config_file))
    return xr.open_mfdataset(str(output_folder / "backtrack_*.nc")).e_track.load()


def test_moving_tagging_region(tmp_path):
    """A region that disappears is the same as a shorter tagging period."""
    region = xr.open_dataarray(REGION_FILE).drop_vars("time")
    times = xr.date_range("2022-08-31T00:00", "2022-08-31T23:00", freq="10min")
    moving_region = region.expand_dims(time=times)
    moving_region = moving_region.where(moving_region.time > times[18 * 6], 0)
    moving_region.to_netcdf(tmp_path / "region.nc")

    expected = track(tmp_path / "short", tagging_start_date="2022-08-31T18:00")
    result = track(tmp_path / "moving", tagging_region=str(tmp_path / "region.nc"))

    assert expected.sum() > 0
    # The smallest numbers (1e-40) have few digits, so ignore differences there
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-30)


def test_restart(tmp_path):
    """Tracking in two parts should give the same result as tracking in one go.

    Backward tracking starts at the end date, so the second part continues from
    halfway to the start of the day.
    """
    halfway = "2022-08-31T12:00"
    expected = track(tmp_path / "one_go")

    track(tmp_path / "two_parts", tracking_start_date=halfway)
    result = track(tmp_path / "two_parts", tracking_end_date=halfway, restart=True)

    np.testing.assert_allclose(result, expected, rtol=1e-5)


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


def test_input_is_read_once(tmp_path, monkeypatch):
    """Reading is slow, so read each time in the input once, also if a timestep is in
    two intervals (480 seconds doesn't fit in an hour)."""
    files_opened = []
    read = io.read_or_retry
    monkeypatch.setattr(
        io, "read_or_retry", lambda f: files_opened.append(f) or read(f)
    )
    io.read_input.cache_clear()

    track(tmp_path / "output", timestep=480)

    assert len(files_opened) == 1 + 24, "expected once for the grid, and once per hour"


def test_start_between_input_times(tmp_path):
    """The output has the same order of dimensions as the input, also if we start halfway
    an interval, and longitude is the first coordinate in the file."""
    assert next(iter(xr.open_dataset(INPUT_DIR / INPUT_FILE).coords)) == "longitude"
    result = track(tmp_path / "output", tracking_end_date="2022-08-31T20:30")
    assert result.dims == ("time", "latitude", "longitude")
