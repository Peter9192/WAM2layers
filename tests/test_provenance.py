"""Does our output tell how it was made, and give credit to the makers of the data?"""

import json

import pytest
import xarray as xr

import wam2layers as wam
from wam2layers.downloading import log_download, read_downloads
from wam2layers.io import FILE
from wam2layers.provenance import (
    CREDIT,
    add_dates,
    describe_step,
    join_history,
    read_steps,
)

INPUT_FILES = f"tests/test_data/verify_output/preprocessed_data/{FILE}"
BOX = [4, 48, 7, 52]


@pytest.fixture
def wam_input():
    """Return input that knows its download and preprocessing, and what the licence asks."""
    data = wam.read_input(INPUT_FILES, "2022-08-31T12:00", "2022-08-31T15:00")
    data.attrs = {name: f"{name} of https://doi.org/10.1/x: good." for name in CREDIT}
    data.attrs["history"] = join_history(
        describe_step("era5.download", box=BOX),
        describe_step("era5.preprocess", box=BOX, clouds=False),
    )
    return data


def run(wam_input, **settings):
    region = wam.load_region(BOX, wam_input)
    tags = wam.create_tags(region, wam_input, "2021-01-01", "2023-01-01")
    return wam.track(wam_input, rain=tags, **settings)


def test_every_step_is_in_the_file(wam_input, tmp_path):
    """The output tells all settings, so that somebody else can do the same."""
    wam.write_output(run(wam_input, timestep=300), tmp_path)
    [file] = tmp_path.glob("*.nc")
    result = wam.read_output(file)

    steps = read_steps(result)
    names = ["era5.download", "era5.preprocess", "load_region", "create_tags", "track"]
    assert list(steps) == names
    assert steps["era5.preprocess"] == {"box": BOX, "clouds": False}
    assert steps["load_region"] == {"region": BOX}
    assert steps["create_tags"]["start"].startswith("2021-01-01")
    assert steps["track"] == {"timestep": 300, "mixing": 3, "periodic": "False"}
    assert all(f"wam2layers {wam.__version__}" in x for x in result.history.split("\n"))
    for name in CREDIT:
        assert wam_input.attrs[name] in result.attrs[name]


def test_credit_in_the_report(wam_input, tmp_path):
    """With links, and with all settings."""
    wam.create_report([run(wam_input)], tmp_path / "report.html")
    page = (tmp_path / "report.html").read_text()
    link = '<a href="https://doi.org/10.1/x">https://doi.org/10.1/x</a>: good.'
    for name in ["To cite", "Licence of the input", "Acknowledgement"]:
        assert f"<th>{name}</th>" in page
    assert page.count(link) >= 3
    assert "<th>era5.preprocess: clouds</th><td>False</td>" in page


def test_credit_of_all_runs(wam_input):
    other = wam_input.assign_attrs(license="Another licence")
    fig, _ = wam.plot_comparison({"one": run(wam_input), "two": run(other)})
    text = fig.get_supxlabel()
    assert "one: source of" in text and "acknowledgement of" in text
    assert "two: source of" in text and "Another licence" in text


def test_warn_for_different_settings(wam_input, caplog):
    """The timestep can differ, but the clouds should be the same."""
    wam.compare({"a": run(wam_input), "b": run(wam_input, timestep=300)})
    assert not caplog.text
    clouds = describe_step("merra2.preprocess", box=BOX, clouds=True)
    other = wam_input.assign_attrs(history=clouds)
    wam.compare({"a": run(wam_input), "b": run(other)})
    assert "setting for preprocess: clouds: {'a': False, 'b': True}" in caplog.text
    assert len(caplog.records) == 1


def test_dates_of_downloads(tmp_path):
    """Journals ask when you downloaded the data. Without a date, we say so."""
    credit = {"references": "Data, {accessed}", "acknowledgement": "Year {year}"}
    assert "unknown" in add_dates(credit, read_downloads(tmp_path))["references"]
    log_download(tmp_path, "era5.download", start="2021-07-01")
    downloads = read_downloads(tmp_path).replace("20", "19", 1)
    result = add_dates(credit, downloads)
    assert result["references"] == f"Data, accessed on {downloads[:10]}"
    assert result["acknowledgement"] == f"Year {downloads[:4]}"


def test_history_of_other_programs():
    """Lines that we didn't write stay, but we can't read the settings."""
    history = join_history("Mon Jan 1: cdo sellonlatbox", None, describe_step("x", a=1))
    data = xr.Dataset(attrs={"history": history})
    assert history.startswith("Mon Jan 1: cdo sellonlatbox\n")
    assert read_steps(data) == {"x": {"a": 1}}
    assert json.dumps(read_steps(data))
