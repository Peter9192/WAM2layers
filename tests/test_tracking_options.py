"""Tests for options of the tracking, by comparing runs that should be equal."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapefile
import xarray as xr
import yaml

from wam2layers.analysis.visualization import (
    _plot_input,
    _plot_output,
    get_centre,
    get_projection,
)
from wam2layers.config import Config
from wam2layers.tracking import io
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


def plot_data(config_file, plot):
    """Make a figure, and return the data in it."""
    config = Config.from_yaml(config_file)
    ax = plt.figure().add_subplot(projection=get_projection(get_centre(config)))
    plot(config, ax)
    return ax.collections[0].get_array()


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


def test_box_or_file(tmp_path):
    """The same region gives the same result as a box, a netCDF file or a shapefile."""
    west, south, east, north = 4, 48, 7, 52
    expected = track(tmp_path / "box", tagging_region=[west, south, east, north])

    grid = xr.open_dataset(INPUT_DIR / INPUT_FILE)[["latitude", "longitude"]]
    in_lat = (grid.latitude >= south) & (grid.latitude <= north)
    in_lon = (grid.longitude >= west) & (grid.longitude <= east)
    region = (in_lat & in_lon).astype(float).rename("tagging_region")
    region.to_netcdf(tmp_path / "region.nc")

    # A box includes grid cells by their centre, a shapefile by their area
    half = 0.25 / 2
    west, south, east, north = west - half, south - half, east + half, north + half
    with shapefile.Writer(tmp_path / "region.shp") as file:
        file.field("name")
        file.record("box")
        file.poly([[(west, south), (west, north), (east, north), (east, south)]])

    assert expected.sum() > 0
    for name in ["region.nc", "region.shp"]:
        result = track(tmp_path / name[-3:], tagging_region=str(tmp_path / name))
        np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-30)


@pytest.mark.parametrize("plot", [_plot_input, _plot_output])
def test_figures_with_moving_region(tmp_path, plot):
    """A region that has a time dimension but stays in place gives the same figure, also
    if the file with the region has fewer times than the input."""
    region = xr.open_dataarray(REGION_FILE).drop_vars("time")
    times = xr.date_range("2022-08-31T06:00", periods=2, freq="12h")
    region.expand_dims(time=times).to_netcdf(tmp_path / "region.nc")

    track(tmp_path / "fixed")
    track(tmp_path / "moving", tagging_region=str(tmp_path / "region.nc"))
    expected = plot_data(tmp_path / "fixed.yaml", plot)
    result = plot_data(tmp_path / "moving.yaml", plot)

    assert expected.sum() > 0
    np.testing.assert_allclose(result, expected, rtol=1e-5)


@pytest.mark.parametrize("plot", [_plot_input, _plot_output])
def test_figures_across_antimeridian(tmp_path, plot):
    """The map shows only the tracking domain, in one piece."""
    ds = xr.open_dataset(INPUT_DIR / INPUT_FILE)
    longitude = (ds.longitude + 175 + 180) % 360 - 180  # from 0-10 to 175--175
    ds = ds.assign_coords(longitude=longitude).sortby("longitude")
    (tmp_path / "input").mkdir()
    ds.to_netcdf(tmp_path / "input" / INPUT_FILE)

    track(
        tmp_path / "output",
        preprocessed_data_folder=str(tmp_path / "input"),
        tracking_domain=[176, 46, -176, 54],
        tagging_region=[179, 48, -178, 52],
    )
    data = plot_data(tmp_path / "output.yaml", plot)

    assert data.sum() > 0
    west, east = plt.gca().get_xlim()
    assert east - west < 8


def test_region_on_another_grid(tmp_path):
    """Stop if the region has the same shape as the input, but is somewhere else."""
    region = xr.open_dataarray(REGION_FILE)
    region["longitude"] = region.longitude + 1
    region.to_netcdf(tmp_path / "region.nc")

    with pytest.raises(ValueError, match="another grid"):
        track(tmp_path / "output", tagging_region=str(tmp_path / "region.nc"))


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
    """Reading is slow, so read each time in the input once."""
    files_opened = []
    read = io.read_or_retry
    monkeypatch.setattr(
        io, "read_or_retry", lambda f: files_opened.append(f) or read(f)
    )
    io.read_input.cache_clear()

    track(tmp_path / "output")

    assert len(files_opened) == 1 + 24, "expected once for the grid, and once per hour"


def test_timestep_that_does_not_fit(tmp_path, caplog):
    """480 seconds doesn't fit in an hour, so it becomes 8 equal timesteps of 450."""
    caplog.set_level("INFO")
    expected = track(tmp_path / "fits", timestep=450)
    assert "Timestep shortened" not in caplog.text
    result = track(tmp_path / "does_not_fit", timestep=480)
    assert "Timestep shortened from 480 to 450 seconds" in caplog.text
    xr.testing.assert_identical(result, expected)


def test_start_between_input_times(tmp_path):
    """The output has the same order of dimensions as the input, also if we start halfway
    an interval, and longitude is the first coordinate in the file."""
    assert next(iter(xr.open_dataset(INPUT_DIR / INPUT_FILE).coords)) == "longitude"
    result = track(tmp_path / "output", tracking_end_date="2022-08-31T20:30")
    assert result.dims == ("time", "latitude", "longitude")
