"""Tests for the config file and the options on the command line."""

import inspect
import json
from pathlib import Path

import cyclopts
import pytest
import xarray as xr
import yaml
from command_line import run, write_config

from wam2layers.cli import app, list_settings, read_config
from wam2layers.io import read_output
from wam2layers.scripts.track import run_experiment

CONFIG_FILE = Path("tests/test_data/config_rhine.yaml")
INPUT_DIR = Path("tests/test_data/verify_output/preprocessed_data")


@pytest.fixture
def config_file(tmp_path):
    """Return a config file of the Rhine case, that needs no preprocessing."""
    file = tmp_path / "config.yaml"
    folders = {
        "preprocessed_data_folder": INPUT_DIR,
        "output_folder": tmp_path / "output",
    }
    write_config(file, CONFIG_FILE, **folders)
    return file


def read_settings(output_folder):
    """Return the settings in the first output file."""
    attrs = xr.open_dataset(next(output_folder.glob("backtrack_*.nc"))).attrs
    settings = json.loads(attrs["WAM2Layers_config"])
    assert settings["timestep"] == attrs["timestep"]  # that the tracking really used
    return settings


def test_options_go_before_the_config_file(config_file, tmp_path):
    box = ["--tagging-region", -4, 48, 7, 52]  # not an option called -4
    options = ["--timestep", 1800, "--output-folder", tmp_path / "other", *box]
    run("track", config_file, *options)

    settings = read_settings(tmp_path / "other")
    assert settings["timestep"] == 1800
    assert settings["tagging_region"] == [-4, 48, 7, 52]
    assert settings["mixing_factor"] == 3
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("name", ["--kvf", "--mixing-factor"])
def test_both_names_of_the_mixing(config_file, tmp_path, name):
    """The old name also works, and goes before the config file."""
    run("track", config_file, name, 1, "--timestep", 3600)
    [file, *_] = (tmp_path / "output").glob("backtrack_*.nc")
    output = read_output(file)
    assert output.mixing_factor == 1
    assert json.loads(output.WAM2Layers_config)["mixing_factor"] == 1

    older = xr.load_dataset(file)
    older.attrs["mixing"] = older.attrs.pop("mixing_factor")
    older.to_netcdf(tmp_path / "older.nc")
    assert read_output(tmp_path / "older.nc").mixing_factor == 1


def test_region_that_is_gone(config_file, tmp_path, caplog):
    """Without the file of the region, there is still a figure, without the outline."""
    region = tmp_path / "region.nc"
    region.write_bytes(Path("tests/test_data/region_rhine.nc").read_bytes())
    run("track", config_file, "--tagging-region", region)
    region.unlink()
    run("visualize", "output", tmp_path / "output")
    assert f"we can't find {region}" in caplog.text
    assert (tmp_path / "output/figures/cumulative_sources.png").exists()


def test_without_config_file(config_file, tmp_path):
    """All settings can be options."""
    settings = yaml.safe_load(config_file.read_text()) | {"timestep": 1800}
    options = []
    for name in inspect.signature(run_experiment).parameters:
        option, value = f"--{name.replace('_', '-')}", settings[name]
        if value is True:
            options += [option]
        elif value is False:
            options += [option.replace("--", "--no-", 1)]
        elif value is not None:
            options += [option, value]
    run("track", *options)
    assert read_settings(tmp_path / "output")["timestep"] == 1800


@pytest.mark.parametrize("file", ["figures/cumulative_sources.png", "report.html"])
def test_settings_from_the_output(config_file, tmp_path, caplog, file):
    """The figure and the report only need the output folder, and find the region too."""
    command = ["visualize", "output"] if "png" in file else ["generate", "report"]
    run("track", config_file)
    run(*command, config_file)
    with_config = (tmp_path / "output" / file).read_bytes()
    (tmp_path / "output" / file).unlink()

    run(*command, tmp_path / "output")
    assert (tmp_path / "output" / file).read_bytes() == with_config
    assert "No outline" not in caplog.text


def test_wrong_option(config_file):
    with pytest.raises(cyclopts.UnknownOptionError, match="--timestep"):
        run("track", config_file, "--timestp", 300)
    with pytest.raises(cyclopts.CoercionError, match="forward"):
        run("track", config_file, "--tracking-direction", "sideways")


@pytest.mark.parametrize("stage", ["preprocess", "tracking", "tagging"])
def test_end_before_start(config_file, tmp_path, stage):
    command = ["track", config_file]
    if stage == "preprocess":
        command = [
            "preprocess",
            "era5",
            CONFIG_FILE,
            "--preprocessed-data-folder",
            tmp_path,
        ]
    with pytest.raises(ValueError, match="should be later than|before it starts"):
        run(*command, f"--{stage}-end-date", "2022-08-30")


def test_unknown_setting(config_file, caplog):
    """Mention a mistake or a removed setting, but not the settings of other commands."""
    config_file.write_text(config_file.read_text() + "\nperiodic: true")
    run("track", config_file)
    warnings = [message for message in caplog.messages if "Ignored" in message]
    assert len(warnings) == 1
    assert "Ignored periodic in" in warnings[0] and "CHANGELOG" in warnings[0]


@pytest.mark.parametrize(
    "file", ["example_config.yaml", *Path("configs").glob("*.yaml")], ids=str
)
def test_our_config_files(file):
    """The examples have all settings for the tracking, and no others than we know."""
    settings = read_config(file).keys()
    arguments = inspect.signature(run_experiment).parameters.items()
    required = {
        name for name, argument in arguments if argument.default is argument.empty
    }
    assert required <= settings <= list_settings(app)


def test_older_config_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # for Windows
    file = tmp_path / "config.yaml"
    file.write_text("output_folder: ~/output\noutput_frequency: 6H\nkvf: 3")
    expected = {"output_folder": str(tmp_path / "output"), "output_frequency": "6h"}
    assert read_config(file) == expected | {"mixing_factor": 3}
