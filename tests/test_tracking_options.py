"""Tests for options of the tracking, by comparing runs that should be equal."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapefile
import xarray as xr
import yaml

from wam2layers import tracking
from wam2layers.analysis.visualization import (
    _plot_input,
    get_centre,
    get_projection,
)
from wam2layers.cli import run_experiment, visualize_output
from wam2layers.config import BoundingBox, Config
from wam2layers.io import FILE, load_region, read_input
from wam2layers.transport import calculate_fz
from wam2layers.utils.grid import get_cell_sizes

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


def output_figure(config_file, monkeypatch):
    """Make the figure of the output as the command does, and return its map."""
    figures = []
    monkeypatch.setattr(
        "wam2layers.cli.save_figure", lambda fig, _: figures.append(fig)
    )
    visualize_output(config_file)
    return figures[0].axes[0]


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


def test_without_config(tmp_path):
    """You can call the functions yourself, with texts and lists, and without output files."""
    box, domain, day = [4, 48, 7, 52], [1, 46, 9, 54], "2022-08-31"
    options = {"timestep": 900, "kvf": 0}
    expected = track(
        tmp_path / "config", tagging_region=box, tracking_domain=domain, **options
    )

    start, end = f"{day}T00:00", f"{day}T23:00"
    wam_input = read_input(f"{INPUT_DIR}/{FILE}", start, end, domain)
    region = load_region(box, wam_input)
    tags = tracking.create_tags(region, wam_input, f"{day}T12:00", end)
    output = tracking.track(wam_input, rain=tags, timestep=900, mixing=0)

    result, expected = output.found.sum("layer"), expected.sum("time")
    assert expected.sum() > 0
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-30)


def test_calendar_of_the_input(tmp_path):
    """The calendar comes from the input, so you don't need to set it for the tracking."""
    wam_input = xr.open_dataset(INPUT_DIR / INPUT_FILE)
    wam_input = wam_input.convert_calendar("noleap", use_cftime=True)
    (tmp_path / "input").mkdir()
    wam_input.to_netcdf(tmp_path / "input" / INPUT_FILE)

    expected = track(tmp_path / "standard")
    result = track(
        tmp_path / "noleap", preprocessed_data_folder=str(tmp_path / "input")
    )
    assert result.time.dt.calendar == "noleap"
    assert expected.sum() > 0
    np.testing.assert_array_equal(result, expected)


def test_output_of_two_days(tmp_path):
    """One output file for two days is the same as the sum of a file for each day."""
    today = xr.open_dataset(INPUT_DIR / INPUT_FILE)
    today = today.fillna(0)  # the transport at the first time is unknown
    yesterday = today.assign_coords(time=today.time - np.timedelta64(1, "D"))
    (tmp_path / "input").mkdir()
    today.to_netcdf(tmp_path / "input" / INPUT_FILE)
    yesterday.to_netcdf(tmp_path / "input/2022-08-30_fluxes_storages.nc")

    options = {
        "preprocessed_data_folder": str(tmp_path / "input"),
        "tracking_start_date": "2022-08-30T00:00",
        "tagging_start_date": "2022-08-30T00:00",
    }
    expected = track(tmp_path / "1D", output_frequency="1D", **options)
    result = track(tmp_path / "2D", output_frequency="2D", **options)
    assert (expected.time.size, result.time.size) == (2, 1)
    assert (expected.sum(["latitude", "longitude"]) > 0).all()
    np.testing.assert_allclose(
        result.sum("time"), expected.sum("time"), rtol=1e-5, atol=1e-30
    )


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

    in_debug_folder = xr.open_dataarray(tmp_path / "shp/debug/tagging_region.nc")
    np.testing.assert_allclose(in_debug_folder, region, atol=1e-6)


@pytest.mark.parametrize("plot", [_plot_input])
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


def move_to_antimeridian(data):
    """Move data from 0-10 to 175--175 degrees. The antimeridian splits it in two."""
    longitude = (data.longitude + 175 + 180) % 360 - 180
    return data.assign_coords(longitude=longitude).sortby("longitude")


@pytest.mark.parametrize(
    ("domain", "moved_domain"),
    [
        (None, None),
        ([-1, 40, 11, 60], [174, 40, -174, 60]),  # more than all data
        ([4.7, 46, 9.1, 54], [179.7, 46, -175.9, 54]),  # 179.75 is the first column
    ],
)
@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_region_across_antimeridian(tmp_path, direction, domain, moved_domain):
    """The same weather in another place gives the same result."""
    region = xr.open_dataset(REGION_FILE)
    region["tagging_region"] = region.tagging_region.where(region.longitude < 7, 0)
    for name, move in {
        "here": lambda data: data,
        "moved": move_to_antimeridian,
    }.items():
        (tmp_path / name).mkdir()
        move(xr.open_dataset(INPUT_DIR / INPUT_FILE)).to_netcdf(
            tmp_path / name / INPUT_FILE
        )
        move(region).to_netcdf(tmp_path / name / "region.nc")

    def track(name, domain):
        config = Config.from_yaml(CONFIG_FILE)
        config.tracking_direction = direction
        config.tracking_domain = BoundingBox(*domain) if domain else None
        config.preprocessed_data_folder = tmp_path / name
        config.tagging_region = tmp_path / name / "region.nc"
        config.output_folder = tmp_path / name / "output"
        config.to_file(tmp_path / f"{name}.yaml")
        run_experiment(str(tmp_path / f"{name}.yaml"))
        return xr.open_mfdataset(str(tmp_path / name / "output/*track_*.nc")).load()

    expected, result = track("here", domain), track("moved", moved_domain)

    found = expected.p_track_lower if direction == "forward" else expected.e_track
    assert found.sum() > 0
    assert result.longitude[0] > 174 and result.longitude[-1] < -174  # in one piece
    for name in expected.data_vars:
        if "bnds" not in name:
            np.testing.assert_array_equal(result[name], expected[name])


@pytest.mark.parametrize("domain", [None, [176, 46, -176, 54]])
@pytest.mark.parametrize("plot", [_plot_input])
def test_figures_across_antimeridian(tmp_path, plot, domain):
    """The map shows only the tracking domain, in one piece."""
    (tmp_path / "input").mkdir()
    ds = move_to_antimeridian(xr.open_dataset(INPUT_DIR / INPUT_FILE))
    ds.to_netcdf(tmp_path / "input" / INPUT_FILE)

    track(
        tmp_path / "output",
        preprocessed_data_folder=str(tmp_path / "input"),
        tracking_domain=domain,
        tagging_region=[179, 48, -178, 52],
    )
    data = plot_data(tmp_path / "output.yaml", plot)

    assert data.sum() > 0
    west, east = plt.gca().get_xlim()
    assert east - west < 11


@pytest.mark.parametrize("domain", [None, [176, 46, -176, 54]])
def test_output_figure_across_antimeridian(tmp_path, monkeypatch, domain):
    """The map shows only the tracking domain, in one piece, with the region in it."""
    (tmp_path / "input").mkdir()
    ds = move_to_antimeridian(xr.open_dataset(INPUT_DIR / INPUT_FILE))
    ds.to_netcdf(tmp_path / "input" / INPUT_FILE)
    found = track(
        tmp_path / "output",
        preprocessed_data_folder=str(tmp_path / "input"),
        tracking_domain=domain,
        tagging_region=[179, 48, -178, 52],
    )
    ax = output_figure(tmp_path / "output.yaml", monkeypatch)

    assert found.sum() > 0
    np.testing.assert_allclose(
        ax.collections[0].get_array(), found.sum("time"), rtol=1e-5
    )
    west, east = ax.get_xlim()
    assert east - west < 11
    # Relative to the centre of the map, which is at 180 degrees
    outline = ax.collections[1].get_paths()[0].vertices[:, 0]
    assert -1.5 < outline.min() < outline.max() < 2.5


def test_output_figure_of_part_of_a_day(tmp_path, monkeypatch):
    """The figure finds all files, also if the tracking doesn't start at midnight."""
    options = {
        "tracking_start_date": "2022-08-31T01:00",
        "output_frequency": "6h",
    }
    found = track(tmp_path / "output", **options)
    ax = output_figure(tmp_path / "output.yaml", monkeypatch)

    assert len(found.time) == 4
    np.testing.assert_allclose(
        ax.collections[0].get_array(), found.sum("time"), rtol=1e-5
    )


def test_outline_of_moving_region(tmp_path, monkeypatch):
    """The outline is around everywhere the region was while we tagged, and not before."""
    region = xr.open_dataarray(REGION_FILE).drop_vars("time")
    west, east = (region.longitude < 4) * 1, (region.longitude > 6) * 1
    times = xr.date_range("2022-08-31T00:00", periods=2, freq="18h")
    moving = xr.concat([west, east], "time").assign_coords(time=times)
    moving = moving.broadcast_like(region).transpose("time", "latitude", "longitude")
    moving.to_netcdf(tmp_path / "region.nc")

    file = str(tmp_path / "region.nc")
    track(tmp_path / "a", tagging_region=file, tagging_start_date="2022-08-31T18:00")
    ax = output_figure(tmp_path / "a.yaml", monkeypatch)
    lines = [path.vertices[:, 0] for path in ax.collections[1].get_paths()]
    assert np.concatenate(lines).min() > 5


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


def test_start_between_input_times(tmp_path):
    """The output has the same order of dimensions as the input, also if we start halfway
    an interval, and longitude is the first coordinate in the file."""
    assert next(iter(xr.open_dataset(INPUT_DIR / INPUT_FILE).coords)) == "longitude"
    result = track(tmp_path / "output", tracking_end_date="2022-08-31T20:30")
    assert result.dims == ("time", "latitude", "longitude")


@pytest.mark.parametrize("domain", [None, [-4, 1, 4, 9]])
@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_input_of_older_versions(tmp_path, caplog, direction, domain):
    """Files without the average transport give the same result as those that have it.

    Also in a smaller domain. The vertical flux along its edges is known in the new file,
    but not in the old one. That makes no difference, because the tag is removed there.
    """
    config = Config.from_yaml("tests/test_data/config_west_africa.yaml")
    config.tracking_direction = direction
    config.tracking_domain = domain
    file = "1979-07-01_fluxes_storages.nc"
    old = xr.open_dataset(config.preprocessed_data_folder / file).load()
    assert "s_lower" in old

    new = old[["precip", "evap"]]
    for name in ["s", "fx", "fy"]:
        layers = [old[f"{name}_lower"], old[f"{name}_upper"]]
        new[name] = xr.concat(layers, xr.Variable("layer", ["lower", "upper"]))
    new = new.transpose("time", "layer", "latitude", "longitude")
    before, after = new.shift(time=1), new
    new = new.assign({n: (before[n] + after[n]) / 2 for n in ["fx", "fy"]})
    area, dy, dx = get_cell_sizes(new)
    grid = {"area": area, "dy": dy, "dx": dx}
    fz = [
        calculate_fz(
            *[new[n].values[hour] for n in ["fx", "fy", "precip", "evap"]],
            *[s.values[hour] for s in (before.s, after.s)],
            **grid,
            dt=3600,
        )[0]
        for hour in range(new.time.size)
    ]
    new["fz"] = (new.precip.dims, fz)
    (tmp_path / "input").mkdir()
    new.to_netcdf(tmp_path / "input" / file)

    def track(name, input_folder):
        config.preprocessed_data_folder = input_folder
        config.output_folder = tmp_path / name
        config.to_file(tmp_path / f"{name}.yaml")
        run_experiment(str(tmp_path / f"{name}.yaml"))
        return xr.open_mfdataset(str(tmp_path / name / "*track_*.nc")).load()

    expected = track("old", config.preprocessed_data_folder)
    assert "made with an older version" in caplog.text
    caplog.clear()
    result = track("new", tmp_path / "input")
    assert "made with an older version" not in caplog.text
    found = expected.p_track_lower if direction == "forward" else expected.e_track
    assert found.sum() > 0
    states = ["s_track_lower_restart", "s_track_upper_restart"]
    for name in [*states, "losses", found.name]:
        largest = expected[name].max().item()
        np.testing.assert_allclose(result[name], expected[name], atol=1e-5 * largest)


def test_missing_transport(tmp_path):
    """Without data of the day before, a file has no transport for its first interval."""
    today = xr.open_dataset(INPUT_DIR / INPUT_FILE)
    yesterday = today.assign_coords(time=today.time - np.timedelta64(1, "D"))
    (tmp_path / "input").mkdir()
    today.to_netcdf(tmp_path / "input" / INPUT_FILE)
    yesterday.to_netcdf(tmp_path / "input/2022-08-30_fluxes_storages.nc")

    with pytest.raises(ValueError, match="transport between 2022-08-30 23:00:00 and"):
        track(
            tmp_path / "output",
            preprocessed_data_folder=str(tmp_path / "input"),
            tracking_start_date="2022-08-30T20:00",
        )
