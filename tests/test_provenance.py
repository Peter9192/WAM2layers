"""Does our output tell how it was made, and give credit to the makers of the data?"""

import pytest
import xarray as xr

import wam2layers as wam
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
    assert steps["track"] == {"timestep": 300, "mixing_factor": 3, "periodic": "False"}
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


def test_dates_of_downloads():
    """Journals ask when you downloaded the data. Without a date, we say so."""
    credit = {"references": "Data, {accessed}", "acknowledgement": "Year {year}"}
    assert "unknown" in add_dates(credit, downloads="")["references"]
    downloads = "2021-07-01T12:00:00Z ...\n2022-08-01T12:00:00Z ..."
    result = add_dates(credit, downloads)
    assert result["references"] == "Data, accessed on 2022-08-01"  # the last one
    assert result["acknowledgement"] == "Year 2022"


def test_history_of_other_programs():
    """Lines that we didn't write stay, but we can't read the settings."""
    other = "Mon Jan 1: cdo expr,{x=y} a.nc b.nc"
    history = join_history(other, None, describe_step("x", a=1))
    data = xr.Dataset(attrs={"history": history})
    assert history.startswith(f"{other}\n")
    assert read_steps(data) == {"x": {"a": 1}}
