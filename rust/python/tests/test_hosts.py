"""The same results in every way to run the engine from Python, and useful error messages."""

from pathlib import Path

import numpy as np
import pytest
import wam2layers_rs
import xarray as xr

from wam2layers.utils.grid import get_grid_info

ROOT = Path(__file__).parents[3]
DATA = ROOT / "tests" / "test_data"


@pytest.fixture
def config(tmp_path):
    """Write a config file that puts its output in a temporary folder."""

    def write(name, extra=""):
        text = (DATA / name).read_text()
        text = text.replace("tests/tmp/preprocessed_data", str(tmp_path / "pre"))
        text = text.replace("tests/tmp/output_data", str(tmp_path / "out"))
        text = text.replace("tests/test_data", str(DATA))
        path = tmp_path / name
        path.write_text(text + "\n" + extra)
        return str(path)

    return write


@pytest.mark.parametrize(
    "name, last",
    [
        ("config_rhine.yaml", "backtrack_2022-08-31T18-00.nc"),
        ("config_west_africa.yaml", "forwardtrack_1979-07-01T23-00.nc"),
    ],
)
def test_same_as_v3_with_the_same_area(config, name, last):
    """The area of the grid cells explains almost all of the difference with version 3."""
    path = config(name, extra="like_v3: true")
    if "rhine" in name:
        wam2layers_rs.preprocess(path)
    reference = xr.open_dataset(DATA / "verify_output" / last)
    area, _, _ = get_grid_info(reference)
    files = wam2layers_rs.track(path, verbose=False, area=area.astype("f8"))
    result = xr.open_dataset(next(file for file in files if file.endswith(last)))
    for variable in reference.data_vars:
        if variable.endswith("_bnds"):
            continue
        a, b = reference[variable].values, result[variable].values
        assert abs(a - b).max() <= 1.5e-6 * abs(a).max(), variable


def test_numpy_arrays_give_the_same_as_files(config):
    """Read the files with xarray, and do the time loop in Python."""
    files = wam2layers_rs.track(config("config_west_africa.yaml"), verbose=False)

    preprocessed = DATA / "verify_output/preprocessed_data/1979-07-01_fluxes_storages.nc"
    data = xr.open_dataset(preprocessed).load()
    mask = xr.open_dataarray(DATA / "region_lake_volta.nc").values.astype("f4")
    tracker = wam2layers_rs.Tracker(
        data.latitude, data.longitude, direction="forward", timestep=600, kvf=3
    )

    def at(minutes, names):
        hour, rest = divmod(minutes, 60)
        a = [data[name].values[int(hour)] for name in names]
        if rest == 0:
            return a
        b = [data[name].values[int(hour) + 1] for name in names]
        return [a + np.float32(rest / 60) * (b - a) for a, b in zip(a, b)]

    # Six hours, until the first output
    for minutes in range(0, 360, 10):
        states = ["s_upper", "s_lower"]
        s0, s1 = at(minutes, states), at(minutes + 10, states)
        names = ["fx_upper", "fx_lower", "fy_upper", "fy_lower", "evap", "precip"]
        *wind, evap, precip = at(minutes + 5, names)
        fx, fy = tuple(wind[:2]), tuple(wind[2:])
        tracker.step(tuple(s0), tuple(s1), fx, fy, evap, precip, mask)

    expected = xr.open_dataset(files[0]).squeeze()
    results = tracker.results()
    np.testing.assert_array_equal(results["tracked_lower"], expected["p_track_lower"])
    np.testing.assert_array_equal(results["s_track_upper"], expected["s_track_upper_restart"])
    assert results["tracked_lower"].any()


def test_two_layers_from_numpy_arrays(config):
    files = wam2layers_rs.preprocess(config("config_rhine.yaml"))
    expected = xr.open_dataset(files[0]).isel(time=5)

    def read(name):
        da = xr.open_dataarray(DATA / f"era5/ERA5_2022-08-31_{name}.nc").isel(time=5)
        return da.values.astype("f4"), da

    (q, da), (u, _), (v, _), (sp, _) = map(read, ["ml_q", "ml_u", "ml_v", "sp"])
    result = wam2layers_rs.two_layers(q, u, v, sp, levels=da.level.values)
    for name, field in result.items():
        np.testing.assert_allclose(field, expected[name], rtol=1e-6)


def test_mistakes_give_a_python_exception(config):
    with pytest.raises(FileNotFoundError):
        wam2layers_rs.track("there is no such file.yaml")
    with pytest.raises(ValueError, match="fortnight"):
        path = config("config_west_africa.yaml")
        text = Path(path).read_text().replace('"6h"', '"1fortnight"')
        Path(path).write_text(text)
        wam2layers_rs.track(path)
    tracker = wam2layers_rs.Tracker([2, 1, 0], [0, 1, 2], direction="forward", timestep=60)
    wrong = np.zeros((3, 4), "f4")
    with pytest.raises(ValueError, match="shape"):
        tracker.set_storage(wrong, wrong)
