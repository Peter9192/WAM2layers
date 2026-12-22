"""Tests on a small world, where we can do things that the regional test data don't allow."""

import ast
from pathlib import Path

import lonbox
import numpy as np
import pytest
import xarray as xr

from wam2layers.config import Config
from wam2layers.tracking.io import output_path
from wam2layers.tracking.run import output_times, run_experiment

PACKAGES = Path("packages")


@pytest.fixture(scope="module")
def world():
    """Six-hourly data for one day, with random fluxes and storages."""
    rng = np.random.default_rng(0)
    lat, lon = np.arange(80.0, -81, -10), np.arange(-180.0, 180, 10)
    time = xr.date_range("2020-01-01", periods=4, freq="6h", use_cftime=True)
    scales = {
        "fx_upper": (-100, 300),  # mostly westerly, so that much crosses the date line
        "fx_lower": (-100, 200),
        "fy_upper": (-100, 100),
        "fy_lower": (-100, 100),
        "s_upper": (5, 15),
        "s_lower": (5, 15),
        "evap": (0, 1e-4),
        "precip": (0, 1e-4),
    }
    dims = ("time", "latitude", "longitude")
    return xr.Dataset(
        {name: (dims, rng.uniform(*r, (4, 17, 36)).astype("f4")) for name, r in scales.items()},
        {"time": time, "latitude": lat, "longitude": lon},
    )


def run(folder: Path, data: xr.Dataset, direction="forward", **settings) -> dict[str, xr.Dataset]:
    """Run an experiment, and return its output files."""
    (folder / "input").mkdir(parents=True, exist_ok=True)
    data.to_netcdf(folder / "input" / "2020-01-01_fluxes_storages.nc")
    start, end = "2020-01-01T00:00", "2020-01-01T18:00"
    defaults = dict(
        filename_template="unused",
        preprocessed_data_folder=str(folder / "input"),
        output_folder=str(folder / "output"),
        tracking_direction=direction,
        tagging_region=[150, -30, 178, 30],
        preprocess_start_date=start,
        preprocess_end_date=end,
        tracking_start_date=start,
        tracking_end_date=end,
        tagging_start_date=start,
        tagging_end_date=end,
        input_frequency="6h",
        output_frequency="6h",
        timestep=1800,
        level_type="model_levels",
        levels="All",
        restart=False,
        periodic_boundary=True,
        kvf=3,
    )
    config = Config(**(defaults | settings))
    config.to_file(folder / "config.yaml")
    run_experiment(folder / "config.yaml")
    return {str(t): xr.load_dataset(output_path(t, config)) for t in output_times(config)}


def assert_same(a: xr.Dataset, b: xr.Dataset, tolerance=1e-6):
    for name in a.data_vars:
        if "bnds" not in name:
            scale = abs(a[name]).max().item()
            np.testing.assert_allclose(
                a[name], b[name], rtol=0, atol=tolerance * scale, err_msg=name
            )


def make_storm(world: xr.Dataset) -> xr.Dataset:
    """Far too much wind, evaporation and rain, so that all limits in the model are needed."""
    storm = world.copy(deep=True)
    for name in ("fx_upper", "fy_upper", "fx_lower", "fy_lower", "evap", "precip"):
        storm[name] *= 50
    return storm


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_limits_work_as_before(world, tmp_path, direction):
    """Compare with the output of WAM2layers 3.3.1 (commit bf31f70) for the same data.

    That version had separate code for the two directions. The data don't go around the world,
    because it had a mistake there.
    """
    storm = make_storm(world).isel(longitude=slice(2, None))
    files = run(tmp_path, storm, direction, periodic_boundary=False)
    output = xr.concat(files.values(), "time", data_vars="minimal")
    reference = f"tests/test_data/verify_output/storm_{direction}.nc"
    with xr.open_dataset(reference) as expected:
        assert expected.gains.sum() > 0
        assert expected.losses[:, 1:-1, 1:-1].sum() > 0
        assert_same(expected, output, tolerance=1e-5)


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_edge_of_the_map_makes_no_difference(world, tmp_path, direction):
    a = run(tmp_path / "a", world, direction)
    b = run(tmp_path / "b", lonbox.start_at(world, 35, relabel=False), direction)
    assert len(a) == 3
    for time in a:
        on_same_map = lonbox.start_at(b[time].drop_vars("longitude_bnds"), -180)
        assert_same(a[time], on_same_map)
    # Tagged water has reached the other side of the map, or this doesn't test anything
    last = list(a.values())[-1 if direction == "forward" else 0]
    other_side = last.sel(longitude=slice(-180, -150) if direction == "forward" else slice(0, 100))
    assert other_side.s_track_lower_restart.max() > 0


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_restart_halfway(world, tmp_path, direction):
    at_once = run(tmp_path / "at_once", world, direction)
    half = {"forward": "tracking_end_date", "backward": "tracking_start_date"}
    other_half = {"backward": "tracking_end_date", "forward": "tracking_start_date"}
    noon = "2020-01-01T12:00"
    parts = run(tmp_path / "parts", world, direction, **{half[direction]: noon})
    parts |= run(
        tmp_path / "parts", world, direction, restart=True, **{other_half[direction]: noon}
    )
    assert parts.keys() == at_once.keys()
    for time in at_once:
        assert_same(at_once[time], parts[time])


def test_cells_without_wind(world, tmp_path):
    calm = world.copy(deep=True)
    for name in ("fx_upper", "fy_upper", "fx_lower", "fy_lower"):
        calm[name][:, 5:12, 25:] = 0
    for ds in run(tmp_path, calm).values():
        assert not any(ds[name].isnull().any() for name in ds.data_vars)


def test_everything_is_accounted_for(world, tmp_path):
    """Also in a storm that is far too strong, so that the limits have to remove and add water."""
    storm = make_storm(world)
    files = list(run(tmp_path, storm).values())
    area = np.cos(np.deg2rad(storm.latitude))
    names = [name for name in files[0].data_vars if "bnds" not in name]
    total = {name: sum((ds[name] * area).sum().item() for ds in files) for name in names}
    last = files[-1]
    still = ((last.s_track_upper_restart + last.s_track_lower_restart) * area).sum().item()
    out = total["p_track_upper"] + total["p_track_lower"] + total["losses"] - total["gains"]
    assert min(total["losses"], total["gains"]) > 1e-4 * total["tagged_evap"]
    np.testing.assert_allclose(still + out, total["tagged_evap"], rtol=1e-6)


def test_tracking_domain_across_the_date_line(world, tmp_path):
    """Selecting a domain gives the same as data that only cover that domain."""
    box = 120, -50, -90, 50
    region = world.isel(latitude=slice(3, 14)).roll(longitude=-30, roll_coords=True)
    region = region.isel(longitude=slice(16))
    assert list(region.longitude[[0, 5, 6, -1]]) == [120, 170, -180, -90]
    a = run(tmp_path / "a", world, tracking_domain=box, periodic_boundary=False)
    b = run(tmp_path / "b", region, periodic_boundary=False)
    for time in a:
        np.testing.assert_array_equal(a[time].longitude, region.longitude)
        np.testing.assert_array_equal(a[time].latitude, region.latitude)
        assert_same(a[time], b[time])


def test_domain_around_the_world_without_periodic_boundary(world, tmp_path, caplog):
    run(tmp_path, world, periodic_boundary=False)
    assert "goes around the world" in caplog.text


def test_packages_are_independent():
    """The packages know nothing about WAM2layers, nor about each other."""
    names = {path.name for path in PACKAGES.iterdir()}
    assert len(names) == 5
    for name in names:
        for file in (PACKAGES / name).rglob("*.py"):
            imported = set()
            for node in ast.walk(ast.parse(file.read_text())):
                if isinstance(node, ast.Import):
                    imported |= {alias.name.split(".")[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom):
                    imported.add((node.module or "").split(".")[0])
            assert not imported & (names - {name} | {"wam2layers"}), file
