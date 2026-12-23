"""Do records notice what they should? And can somebody else read them?"""

import base64
import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import wam2layers as wam
from wam2layers.wings import catalogue, library

DATA = Path(__file__).parents[1] / "test_data"
DAY = DATA / "verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
FACTOR = np.array([2.0])


def twice(water, net, seconds):
    return 2 * abs(net)


def thrice(water, net, seconds):
    return 3 * abs(net)


def from_around(water, net, seconds):
    return FACTOR * abs(net)


@pytest.fixture
def lib(tmp_path):
    return library.Library(tmp_path / "shelf")


def question(lib, day=DAY, where=(5, 47, 8, 50), start="2022-08-31T12", **settings):
    forcing = lib.run(wam.open_forcing, str(day))
    rain = lib.run(wam.region, list(where), forcing) * lib.run(
        wam.during, forcing, start
    )
    return lib.run(wam.track, forcing, rain=rain, **settings)


@pytest.fixture
def figure(lib, tmp_path):
    return lib.run(library.picture, question(lib), "found").save(tmp_path / "map.png")


def command(*words, code=None, where=None):
    around = os.environ | ({"PYTHONPATH": str(code)} if code else {})
    words = [sys.executable, "-m", "wam2layers.wings.library", *map(str, words)]
    return subprocess.run(
        words, capture_output=True, text=True, env=around, cwd=where, check=False
    )


# --- Two different runs never look the same ---


def test_each_difference_gives_another_record(lib, tmp_path):
    """Settings, a function, the region, the time, and another file with the same name."""
    (tmp_path / "other").mkdir()
    with xr.open_dataset(DAY) as day:
        day.assign(precip=day.precip * 1.001).to_netcdf(tmp_path / "other" / DAY.name)
    runs = [
        question(lib),
        question(lib, mixing=0),
        question(lib, mixing=twice),
        question(lib, mixing=thrice),
        question(lib, longest_step=300),
        question(lib, every="6h"),
        question(lib, where=(5, 47, 8, 51)),
        question(lib, start="2022-08-31T13"),
        question(lib, day=tmp_path / "other" / DAY.name),
    ]
    assert len({r.id for r in runs}) == len(runs)


def test_layers_and_recipes(lib):
    files = sorted(map(str, (DATA / "era5").glob("*.nc")))
    ids = set()
    for recipe in (
        wam.recipes.era5,
        wam.recipes.cmip6,
        wam.Recipe(*"quvrep"),
        wam.Recipe(*"quvrex"),
    ):
        air = lib.run(wam.open_atmosphere, files, recipe)
        ids |= {lib.run(wam.to_layers, air, n).id for n in (2, 3, [0.7], [0.8])}
    assert len(ids) == 16


def test_engine(lib, tmp_path, monkeypatch):
    """An engine with the same name but another text is another engine, and is really used."""
    text = "from wam2layers.moves import forward\nimport wam2layers.moves as m\n"
    text += "def backward(moves, chance, tag, books):\n    return m.backward(moves, chance, FACTOR * tag, books)\n"
    runs = [question(lib)]
    for factor in ("1", "0.5"):
        folder = tmp_path / factor
        folder.mkdir()
        (folder / "my_engine.py").write_text(text.replace("FACTOR", factor))
        monkeypatch.syspath_prepend(folder)
        sys.modules.pop("my_engine", None)
        runs.append(question(lib, engine=__import__("my_engine")))
    assert len({r.id for r in runs}) == 3
    one, same, half = (float(r.data.found.sum()) for r in runs)
    assert same == one
    assert half == pytest.approx(one / 2)
    png = lib.run(library.picture, runs[2]).save(tmp_path / "half.png")
    assert (
        command("repeat", png, "--data", DATA).returncode == 1
    )  # its code needs --trust
    done = command("repeat", png, "--data", DATA, "--trust")
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_same_question_is_the_same_record(lib, tmp_path):
    copy = shutil.copy(
        DAY, tmp_path
    )  # another folder, a default written out, 3.0 for 3
    other = library.Library(tmp_path / "other shelf")
    same = question(other, day=copy, mixing=3.0, longest_step=600)
    assert same.id == question(lib).id
    np.testing.assert_array_equal(same.data.found, question(lib).data.found)


def test_the_same_numbers_as_without_records(lib):
    forcing = wam.open_forcing(DAY)
    rain = wam.region([5, 47, 8, 50], forcing) * wam.during(forcing, "2022-08-31T12")
    plain = wam.track(forcing, rain=rain)
    np.testing.assert_array_equal(plain.found, question(lib).data.found)


@pytest.mark.parametrize("mixing", [from_around, lambda water, net, seconds: net])
def test_hidden_values_are_refused(lib, mixing):
    with pytest.raises(library.RecordError):
        question(lib, mixing=mixing)


def test_arrays_need_an_origin(lib):
    forcing = lib.run(wam.open_forcing, str(DAY))
    half = wam.region([5, 47, 8, 50], forcing.data) / 2
    with pytest.raises(library.RecordError, match="rain"):
        lib.run(wam.track, forcing, rain=half)
    half = lib.register(half, source="my notebook")
    assert float(lib.run(wam.track, forcing, rain=half).data.tagged.sum()) > 0


# --- A figure that somebody mails ---


def test_figure_leads_back(figure, tmp_path):
    other = library.Library(tmp_path / "theirs")
    assert (
        other.open(figure, DATA).parent.id
        == question(library.Library(tmp_path / "x")).id
    )
    done = command("repeat", figure, "--data", DATA, where=tmp_path)
    assert done.returncode == 0
    assert done.stdout.rstrip().endswith("THE SAME")
    number = question(library.Library(tmp_path / "y")).id  # as in the corner
    assert (
        f"record {number}: that is the number in the corner"
        in command("what", figure).stdout
    )


def test_recipe_has_no_local_path(figure):
    story = json.dumps(
        {k: v for k, v in library.read_inside(figure).items() if k != "code"}
    )
    assert str(DATA) not in story
    assert str(Path.home()) not in story


def test_changed_and_missing_data(figure, tmp_path):
    done = command("repeat", figure)
    assert done.returncode == 1
    assert f"not found: {DAY.name}" in done.stderr
    data = bytearray(DAY.read_bytes())
    data[len(data) // 2] ^= 1
    (tmp_path / "changed").mkdir()
    (tmp_path / "changed" / DAY.name).write_bytes(data)
    done = command("repeat", figure, "--data", tmp_path / "changed")
    assert done.returncode == 1
    assert f"changed since the recipe was written: {DAY.name}" in done.stderr
    assert "CHANGED" in command("what", figure, "--data", tmp_path / "changed").stdout


def test_changed_code(figure, tmp_path):
    """Says which file changed, and if it matters. The code inside still gives the old numbers."""
    new = tmp_path / "new" / "wam2layers"
    shutil.copytree(library.PACKAGE, new, ignore=shutil.ignore_patterns("__pycache__"))
    text = (new / "forcing.py").read_text()
    (new / "forcing.py").write_text(text + "\n# only a remark\n")
    done = command("repeat", figure, "--data", DATA, code=new.parent)
    assert done.returncode == 0
    assert "forcing.py only has other remarks" in done.stdout

    text = (new / "moves.py").read_text()
    assert text.count("else mixing * abs(net)") == 1
    (new / "moves.py").write_text(
        text.replace("else mixing * abs", "else 0.9 * mixing * abs")
    )
    done = command("repeat", figure, "--data", DATA, code=new.parent)
    assert done.returncode == 1
    assert "region           same" in done.stdout
    assert "track            OTHER" in done.stdout
    assert "Other code: moves.py\n" in done.stdout
    done = command("repeat", figure, "--data", DATA, "--trust", code=new.parent)
    assert done.returncode == 0
    assert "THE SAME, with its own code" in done.stdout


def test_an_old_figure():
    """Made on 23 December 2026, with 10% less mixing in moves.py. It must stay readable, whatever
    happens to the package and to this wing."""
    old = DATA.parents[1] / "scripts/council/mailed.png"
    done = command("repeat", old, "--data", DATA, "--trust")
    assert "moves.py is different" in done.stdout or "different here" in done.stderr
    assert "THE SAME, with its own code" in done.stdout


def test_script(lib, tmp_path):
    output = question(lib, mixing=twice)
    script = tmp_path / "again.py"
    text = library.as_script(output.story()).replace(
        'Path(".")', f"Path({str(DAY.parent)!r})"
    )
    script.write_text(text)
    np.testing.assert_array_equal(
        runpy.run_path(str(script))["output"].found, output.data.found
    )


def test_without_a_recipe(figure, tmp_path, lib):
    from matplotlib.figure import Figure

    Figure().savefig(tmp_path / "plain.png")
    with pytest.raises(library.RecordError, match="screenshot"):
        library.read_inside(tmp_path / "plain.png")
    question(lib).data.to_netcdf(tmp_path / "core.nc")
    with pytest.raises(library.RecordError, match="what was tagged"):
        library.read_inside(tmp_path / "core.nc")


def test_page_and_own_figure(lib, tmp_path):
    record = question(lib)
    page = tmp_path / "page.html"
    page.write_text("<p>hello</p>")
    record.stamp(page)
    record.stamp(page)  # twice is once
    assert page.read_text().count('id="wam2layers"') == 1
    assert library.read_inside(page)["record"] == record.id


# --- Recipes come from strangers ---


@pytest.mark.parametrize(
    "words",
    [
        {"function": "wam2layers.flow:Path.unlink", "code": {}},
        {"function": "wam2layers.wings.library:write_inside", "code": {}},
        {"function": "os:remove", "code": {}},
        {"function": "xarray:to_netcdf"},
        {"function": "mine", "source": "def mine(): 1 / 0"},
    ],
)
def test_a_recipe_can_not_call_anything(words):
    with pytest.raises(library.RecordError):
        library.known(words, trust=False)


def test_a_recipe_that_was_edited(figure, lib):
    story = library.read_inside(figure)
    for one in story["records"].values():
        if "mixing" in one["recipe"].get("settings", {}):
            one["recipe"]["settings"]["mixing"] = 0
    with pytest.raises(library.RecordError, match="by hand"):
        lib.read(story, [DATA])


def test_code_stays_in_its_folder(tmp_path):
    with pytest.raises(library.RecordError, match="outside"):
        library.unpack_code({"code": {"../../evil.py": ""}}, tmp_path)


# --- The shelf and the catalogue ---


def test_shelf(lib, monkeypatch):
    record = question(lib)
    record.keep()
    again = question(library.Library(lib.folder))
    monkeypatch.setattr(again, "call", None)  # it can't be calculated any more
    np.testing.assert_array_equal(again.data.found, record.data.found)
    assert again.about["budget"] == record.about["budget"]
    third = question(library.Library(lib.folder))
    third.keep()  # it is there already
    assert third.about == record.about


def test_catalogue(lib, tmp_path):
    runs = [question(lib), question(lib, mixing=0)]
    for run in runs:
        run.keep()
    runs[0].data.to_netcdf(lib.folder / "from_the_core.nc")
    assert catalogue.write([lib.folder], tmp_path / "all.html") == (2, 1)
    page = (tmp_path / "all.html").read_text()
    assert all(run.id in page for run in runs)
    image = json.loads(page.split("const entries = ")[1].split(";\n")[0])[0]["map"]
    (tmp_path / "saved.png").write_bytes(base64.b64decode(image.split(",")[1]))
    found = library.read_inside(tmp_path / "saved.png")["records"].keys()
    assert len(found & {run.id for run in runs}) == 1  # the map of one of them
