"""Tests for the report: does the page have the numbers of the output?"""

import base64
import gzip
import json
import re
from itertools import pairwise

import numpy as np
import pytest
import xarray as xr

from wam2layers.analysis import report
from wam2layers.analysis.report import create_report
from wam2layers.io import FILE, read_input
from wam2layers.tracking import combine, track
from wam2layers.utils.grid import get_cell_sizes

INPUT_FILES = f"tests/test_data/verify_output/preprocessed_data/{FILE}"
HOURS = [f"2022-08-31T{hour:02d}:00" for hour in (0, 6, 12, 18)]


def track_parts(tag, move=0):
    """Return the output of three periods of six hours, and the region."""
    outputs = []
    periods = list(pairwise(HOURS))
    for period in periods[::-1] if tag == "rain" else periods:
        wam_input = read_input(INPUT_FILES, *period)
        longitude = (wam_input.longitude + move + 180) % 360 - 180
        wam_input = wam_input.assign_coords(longitude=longitude)
        region = xr.zeros_like(wam_input.precip[0])
        region[10:20, 10:25] = 1
        previous = outputs[-1] if outputs else None
        outputs.append(track(wam_input, **{tag: region}, previous=previous))
    return outputs, region


def read_page(file):
    """Return the data in the page, with the maps in mm."""
    page = file.read_text()
    text = re.search(r'id="data">(.*?)</script>', page, re.DOTALL).group(1)
    data = json.loads(text)
    shape = -1, len(data["latitude"]), len(data["longitude"])
    data["unit"] = {}
    for name in ["in_air", "found", "tagged"]:
        data["unit"][name] = data[name]["unit"]
        raw = gzip.decompress(base64.b64decode(data[name]["text"]))
        steps = np.frombuffer(raw, "<i2").reshape(shape).cumsum(axis=0)
        data[name] = (steps * data[name]["unit"]) ** 2
    return data


@pytest.mark.parametrize("tag", ["rain", "evaporation"])
def test_maps_and_budget(tmp_path, tag):
    """The page has the maps and the amounts of the output."""
    outputs, region = track_parts(tag)
    create_report(outputs, tmp_path / "report.html", region)
    data = read_page(tmp_path / "report.html")
    total = combine(outputs)

    ends = [HOURS[2], HOURS[1], HOURS[0]] if tag == "rain" else HOURS[1:]
    assert [time.replace(" ", "T") for time in data["times"]] == ends

    def assert_close(name, frame, expected):
        # The page has square roots, rounded to steps
        assert expected.max() > 0
        step = data["unit"][name]
        result = np.sqrt(data[name][frame])
        np.testing.assert_allclose(result, np.sqrt(expected), rtol=0, atol=0.501 * step)

    assert_close("found", -1, total.found.sum("layer"))
    assert_close("found", 0, outputs[0].found.sum("layer"))
    assert_close("in_air", 1, outputs[1].in_atmosphere.sum("layer"))
    assert_close("tagged", 0, total.tagged)

    area = get_cell_sizes(total)[0]
    np.testing.assert_allclose(data["kg"]["found"][-1], (total.found * area).sum())
    everything = sum(amounts[-1] for amounts in data["kg"].values())
    np.testing.assert_allclose(
        everything, ((total.tagged + total.gained) * area).sum(), rtol=1e-6
    )


def test_lost(tmp_path):
    """Water that the model loses is apart from what went over the edge."""
    outputs, _ = track_parts("rain")
    outputs[1]["lost"] = outputs[1].lost + 0.1
    create_report(outputs, tmp_path / "report.html")
    kg = read_page(tmp_path / "report.html")["kg"]
    total = combine(outputs)
    area = get_cell_sizes(total)[0]
    lost = 0.1 * area.sum() * total.sizes["longitude"] / area.shape[1]
    np.testing.assert_allclose(kg["lost"], [0, lost, lost], rtol=1e-6)
    np.testing.assert_allclose(kg["left"][-1], (total.left_domain * area).sum())


def test_text_in_the_page(tmp_path):
    """It says where the results come from, and loads nothing from elsewhere."""
    outputs, region = track_parts("rain")
    outputs[-1].attrs["WAM2Layers_config"] = '{"mixing_factor": 3, "folder": "<b>"}'
    file = tmp_path / "report.html"
    create_report(iter(outputs), file, region, title="Rhine & <Eifel>")
    page = file.read_text()

    assert "<h1>Rhine &amp; &lt;Eifel&gt;</h1>" in page
    assert "backward, 2022-08-31 00:00 to 2022-08-31 18:00" in page
    assert "<th>Input</th><td>ECMWF Reanalysis v5 (ERA5)" in page
    version, source = read_page(file)["source"]
    assert version.endswith("tracking backward, 2022-08-31 00:00 to 2022-08-31 18:00")
    assert source.startswith("Input: ECMWF Reanalysis v5 (ERA5)")
    assert "<th>mixing_factor</th><td>3</td>" in page and "&lt;b&gt;" in page
    assert not re.search("<!--[A-Z]+-->", page)  # everything is filled in
    assert not re.search(r"<link|\bsrc=|url\(|@import|fetch\(", page)


def test_across_antimeridian(tmp_path):
    """The map and the outline are in one piece, with coastlines from both sides."""
    pytest.importorskip("cartopy")
    outputs, region = track_parts("rain", move=175)
    create_report(outputs, tmp_path / "report.html", region)
    data = read_page(tmp_path / "report.html")
    assert data["longitude"][0] == 175 and data["longitude"][-1] == 185
    [outline] = data["region"]
    # Columns 10 to 24 and rows 10 to 19, with half a cell of 0.25 degrees around them
    assert (min(outline[::2]), max(outline[::2])) == (177.375, 181.125)
    north = data["latitude"][0]
    assert max(outline[1::2]) == north - 2.5 + 0.125
    assert min(outline[1::2]) == north - 4.75 - 0.125


def test_moving_region():
    """The outline is around everywhere it has been."""
    outputs, region = track_parts("rain")
    west, east = (
        region.where(region.longitude < 4, 0),
        region.where(region.longitude >= 4, 0),
    )
    moving = xr.concat([west, east], "time", coords="minimal", compat="override")
    [expected] = report.get_outline(region)
    [result] = report.get_outline(moving)
    assert max(result[::2]) == max(expected[::2])
    assert min(result[::2]) == min(expected[::2])


def test_coarser_maps(tmp_path, monkeypatch):
    """Large maps are averaged over blocks, with the same amount of water."""
    outputs, _ = track_parts("rain")
    monkeypatch.setattr(report, "MOST_COLUMNS", 25)  # there are 41
    create_report(outputs, tmp_path / "report.html")
    data = read_page(tmp_path / "report.html")
    assert len(data["longitude"]) == 21
    grid = xr.Dataset(coords={name: data[name] for name in ["latitude", "longitude"]})
    in_kg = (data["found"][-1] * get_cell_sizes(grid)[0]).sum()
    np.testing.assert_allclose(in_kg, data["kg"]["found"][-1], rtol=0.01)


def test_without_coastlines(tmp_path, monkeypatch):
    """You still get a report without cartopy, with a warning."""
    monkeypatch.setitem(__import__("sys").modules, "cartopy.io", None)
    outputs, _ = track_parts("rain")
    with pytest.warns(UserWarning, match="no coastlines"):
        create_report(outputs[:1], tmp_path / "report.html")
    assert read_page(tmp_path / "report.html")["coast"] == []
