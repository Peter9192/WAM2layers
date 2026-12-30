"""Tests for options of the tracking, by comparing runs that should be equal."""

from pathlib import Path

import numpy as np
import xarray as xr
import yaml

from wam2layers.tracking.run import run_experiment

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


def test_timestep_that_does_not_fit(tmp_path, caplog):
    """480 seconds doesn't fit in an hour, so it becomes 8 equal timesteps of 450."""
    caplog.set_level("INFO")
    expected = track(tmp_path / "fits", timestep=450)
    assert "Timestep shortened" not in caplog.text
    result = track(tmp_path / "does_not_fit", timestep=480)
    assert "Timestep shortened from 480 to 450 seconds" in caplog.text
    xr.testing.assert_identical(result, expected)


def test_strong_flux(tmp_path, caplog):
    """Say where the timestep is too long for the moisture flux, and advise a shorter one."""
    caplog.set_level("INFO")
    track(tmp_path / "short", timestep=120)
    assert (
        "Moisture flux limited at least once in 0.0% of the grid cells" in caplog.text
    )
    assert "A shorter timestep" not in caplog.text

    track(tmp_path / "long", timestep=1800)
    assert "A shorter timestep prevents this" in caplog.text
    output = xr.open_mfdataset(str(tmp_path / "long/backtrack_*.nc"))
    assert 0 < output.flux_factor.min() < 1 and output.flux_factor.max() == 1
