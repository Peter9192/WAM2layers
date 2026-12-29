"""Test the scripts that prepare a dataset for the tracking."""

import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
import xarray as xr

from wam2layers.config import Config
from wam2layers.preprocessing.shared import prep_experiment
from wam2layers.scripts import cmip6, era5_model_levels, era5_pressure_levels
from wam2layers.tracking.run import run_experiment

TEST_DATA = Path("tests/test_data")


def preprocess(config_file, folder):
    """Preprocess with the command line, and return the folder with the results."""
    config = Config.from_yaml(config_file)
    config.preprocessed_data_folder = folder / "command_line"
    config.output_folder = folder / "output"
    config.to_file(folder / "config.yaml")
    prep_experiment(folder / "config.yaml", "ERA5")
    return folder / "command_line"


@pytest.mark.parametrize(
    ("script", "config_file", "folder", "day"),
    [
        (era5_model_levels, "config_rhine.yaml", "era5", "2022-08-31"),
        (era5_pressure_levels, "config_rhine_pl.yaml", "era5_pl", "2020-01-01"),
    ],
)
def test_same_files_as_command_line(tmp_path, script, config_file, folder, day):
    config = Config.from_yaml(f"tests/test_data/{config_file}")
    expected = preprocess(f"tests/test_data/{config_file}", tmp_path)
    times = [str(config.preprocess_start_date), str(config.preprocess_end_date)]
    times = [time.replace(" ", "T") for time in times]
    options = ["--files", f"tests/test_data/{folder}/{script.FILES}"]
    options += ["--output", str(tmp_path / "script")]

    subprocess.run([sys.executable, script.__file__, *times, *options], check=True)

    result = xr.load_dataset(tmp_path / f"script/{day}_fluxes_storages.nc")
    expected = xr.load_dataset(expected / f"{day}_fluxes_storages.nc")
    xr.testing.assert_identical(result.drop_attrs(), expected.drop_attrs())


def test_calculate_each_time_once(tmp_path):
    """A time is the end of one interval and the start of the next, but reading is slow."""
    files = f"tests/test_data/era5/{era5_model_levels.FILES}"
    era5_model_levels.main("2022-08-31T10:00", "2022-08-31T15:00", files, tmp_path)
    assert era5_model_levels.make_layers.cache_info().misses == 7  # and one before


class ImitationOfCDS:
    """Returns our test data, in the format of the Climate Data Store. CI has no key."""

    requests: ClassVar[list] = []

    def retrieve(self, dataset, request, target):
        self.requests.append((dataset, request))
        name = Path(target).name.removesuffix(".part")
        if name == "ERA5_2022-08-31_tcw.nc":  # not in our test data
            name = "ERA5_2022-08-31_sp.nc"
        [folder] = [f for f in ["era5", "era5_pl"] if (TEST_DATA / f / name).exists()]
        data = xr.load_dataset(TEST_DATA / folder / name)
        level = "model_level" if "_ml_" in name else "pressure_level"
        names = {"time": "valid_time", "level": level}
        data = data.rename({k: v for k, v in names.items() if k in data.dims})
        data = data.assign_coords(number=0, expver=("valid_time", ["0001"] * 24))
        data.to_netcdf(target)


@pytest.mark.parametrize(
    ("script", "folder", "day", "n_files"),
    [
        (era5_model_levels, "era5", "2022-08-31", 7),
        (era5_pressure_levels, "era5_pl", "2020-01-01", 10),
    ],
)
def test_download_era5(tmp_path, monkeypatch, script, folder, day, n_files):
    """The files are complete, and give the same results as our test data."""
    module = SimpleNamespace(Client=ImitationOfCDS)
    monkeypatch.setitem(sys.modules, "cdsapi", module)
    monkeypatch.setattr(ImitationOfCDS, "requests", [])
    files = str(tmp_path / "{year}" / script.FILES)
    period = [f"{day}T01:00", f"{day}T03:00"]

    script.download(*period, files, area=(170, 45, -170, 55))

    assert len(ImitationOfCDS.requests) == n_files
    for _, request in ImitationOfCDS.requests:
        assert request["date"] == day
        assert request["area"] == [55, 170, 45, 190]  # north, west, south, east
    script.download(*period, files)
    assert len(ImitationOfCDS.requests) == n_files, "don't download files again"

    if script is era5_model_levels:  # not in our test data
        next(tmp_path.rglob("*_tcw.nc")).unlink()
    script.main(*period, files, tmp_path / "downloaded")
    script.main(*period, str(TEST_DATA / folder / script.FILES), tmp_path / "expected")
    name = f"{day}_fluxes_storages.nc"
    result = xr.load_dataset(tmp_path / "downloaded" / name).drop_attrs()
    expected = xr.load_dataset(tmp_path / "expected" / name).drop_attrs()
    xr.testing.assert_identical(result, expected)


def test_days_to_download():
    """The first interval of a day needs the end of the day before."""
    days = era5_model_levels.days_to_download("2021-07-01", "2021-07-02T06:00")
    assert list(days.day) == [30, 1, 2]


def test_interrupted_download(tmp_path, monkeypatch):
    """Don't use a file that is not complete."""

    class Interrupted:
        def retrieve(self, dataset, request, target):
            Path(target).write_text("the first part")
            raise ConnectionError

    monkeypatch.setitem(sys.modules, "cdsapi", SimpleNamespace(Client=Interrupted))
    file = tmp_path / "data.nc"
    with pytest.raises(ConnectionError):
        era5_model_levels.retrieve("dataset", {}, str(file), None)
    assert not file.exists()


def test_download_is_not_available_yet():
    with pytest.raises(NotImplementedError, match="scripts/download"):
        cmip6.download("2021-07-01", "2021-07-02")


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_preprocess_on_the_fly(tmp_path, direction):
    """Tracking can call the script, and gives the same results as with files."""
    preprocess("tests/test_data/config_rhine.yaml", tmp_path)
    config = Config.from_yaml(tmp_path / "config.yaml")
    config.tracking_direction = direction

    def track(name, **options):
        config.output_folder = tmp_path / name
        config.to_file(tmp_path / f"{name}.yaml")
        run_experiment(tmp_path / f"{name}.yaml", **options)
        return xr.open_mfdataset(str(tmp_path / name / "*.nc")).load().drop_attrs()

    expected = track("with_files")
    for file in (tmp_path / "command_line").glob("*.nc"):
        file.unlink()
    files = "tests/test_data/era5/" + era5_model_levels.FILES
    result = track(
        "on_the_fly", get_input=partial(era5_model_levels.prepare, files=files)
    )

    found = "e_track" if direction == "backward" else "p_track_lower"
    assert result[found].sum() > 0
    xr.testing.assert_identical(result, expected)
