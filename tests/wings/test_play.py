"""The game: the same water as in the core, and a page that says what the core says."""

import base64
import gzip
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import wam2layers as wam
from wam2layers.wings import play

DAY = "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
SHOTS = [
    (0, 50.5, 9.25),
    (1, 50.5, 4.75),
    (0, 47.0, 8.0),
    (1, 45.0, 0.0),
    (0, 53.0, 2.5),
]


@pytest.fixture(scope="module")
def forcing():
    return wam.open_forcing(DAY)


@pytest.fixture(scope="module")
def flow(forcing):
    return wam.Flow(forcing, longest_step=900, keep=True)


@pytest.fixture(scope="module")
def hole(forcing):
    return wam.region([6, 49, 8, 51], forcing)


@pytest.fixture(scope="module")
def page(flow, hole, tmp_path_factory):
    """With two holes; the second is in a corner, where water also leaves the map."""
    path = tmp_path_factory.mktemp("golf") / "golf.html"
    corner = wam.region([8, 45, 10, 48], flow.forcing)
    courses = [
        dict(name="one day", hole=hole, near=play.around(hole, 200), start=0, stop=23),
        dict(name="corner", hole=corner, near=corner, start=5, stop=23),
    ]
    return Path(play.share(flow, courses, path)).read_text(encoding="utf-8")


def score_of_core(flow, hole, spot, start=0):
    """The score of a shot with nothing from the game: only Flow.track."""
    water = flow.forcing.water.isel(time=start, drop=True)
    here = (abs(water.latitude - spot[1]) < 0.01) & (
        abs(water.longitude - spot[2]) < 0.01
    )
    ball = (water * here * (np.arange(2) == spot[0])[:, None, None]).astype(float)
    if start:
        flow = wam.Flow(flow.forcing.isel(time=slice(start, None)), longest_step=900)
    output = flow.track(air=ball)
    return float((output.found * hole * output.area).sum() / (ball * output.area).sum())


def test_world_is_the_core(flow, hole):
    world = play.World(flow)
    chance = world.chance(hole)
    for k, spot in enumerate(SHOTS):
        world.pour(play.Spot(*spot), colour=str(k))
    world.play()
    for k, spot in enumerate(SHOTS):
        core = score_of_core(flow, hole, spot)
        assert world.rained(hole, str(k)) == pytest.approx(core, rel=1e-9, abs=1e-15)
        assert chance.at(play.Spot(*spot)) == pytest.approx(core, rel=1e-9, abs=1e-15)
        balance = world.balance(str(k))
        assert balance.rained + balance.air + balance.edge == pytest.approx(
            1, abs=1e-12
        )
    assert score_of_core(flow, hole, SHOTS[0]) > 0.05  # otherwise all could be zero


def test_saved_moment_stays(flow, hole):
    world = play.World(flow)
    world.pour(play.Spot(*SHOTS[0]), colour="blue")
    world.step()
    saved = world.save()
    air = saved.air["blue"].copy()
    world.play()
    assert saved.hour == 1 and (saved.air["blue"] == air).all()
    assert not np.allclose(world.air["blue"], air)
    saved.play()
    assert (saved.air["blue"] == world.air["blue"]).all()


def test_drought_keeps_its_water(forcing):
    """Rain that doesn't fall stays in the air; it doesn't come back as unexplained."""

    def unexplained(forcing):
        flow = wam.Flow(forcing)
        rest = [
            (m.appeared - m.vanished).sum(0) for i in range(23) for m in flow.moves(i)
        ]
        return sum(rest) / flow.area

    normal = unexplained(forcing)
    assert np.allclose(unexplained(play.imagine(forcing, rain=0)), normal, atol=1e-3)
    assert np.allclose(
        unexplained(play.imagine(forcing, evaporation=0)), normal, atol=1e-3
    )
    renamed = unexplained(forcing.assign(rain=0 * forcing.rain))
    assert (
        abs(renamed - normal).max() > 1
    )  # kg m-2: without `imagine` the rain comes back
    with pytest.raises(ValueError, match="less water"):
        play.imagine(forcing, rain=20 * forcing.rain)


def numbers_in(page):
    about = json.loads(re.search(r"const ABOUT = (.*), PACKED = ", page)[1])
    packed = re.search(r'PACKED = "(.*?)"', page)[1]
    table = np.frombuffer(gzip.decompress(base64.b64decode(packed)), "u1")
    table = table.reshape(-1, len(play.WAYS), *about["shape"]).cumsum(0, dtype="u1")
    return about, table


def test_ways_are_one_step_of_the_core(flow):
    """Without rounding, the parts in the page do exactly what the core does."""
    step = flow.moves(7)[0]
    parts = dict(zip(play.WAYS, play.ways(step)))
    kg = np.random.default_rng(1).random(step.before.shape) * step.before
    books = play.no_books()
    core = wam.moves.forward(step, kg[..., None], 0, books)[..., 0]
    page = kg * (1 - sum(parts.values()))
    for way, (axis, by) in play.NEIGHBOUR.items():
        page += np.roll(kg * parts[way], -by, axis)
    assert np.allclose(page, core, rtol=1e-12)
    assert np.allclose((kg * parts["edge"]).sum(0), books["edge"][..., 0], rtol=1e-12)


def test_rounding_never_gives_too_much():
    parts = np.random.default_rng(1).random((3, len(play.WAYS), 2, 10, 10))
    parts /= parts.sum(axis=1, keepdims=True)  # every cell loses all it has
    left = 1 - play.unpack(*play.rounded(parts)).sum(axis=1)
    assert 0 <= left.min() and left.max() < 0.05


def test_no_cell_gives_more_than_it_has(page):
    about, table = numbers_in(page)
    leaving = play.unpack(table, np.array(about["top"])).sum(axis=1)
    assert 0.5 < leaving.max() <= 1


def test_page_works_alone(page):
    assert len(page) < 5e6
    assert not re.findall(
        r"(?:src|href)\s*=|url\(|import\(|fetch\(", page.split("const ABOUT")[0]
    )
    assert "/*about*/" not in page and "/*packed*/" not in page


def test_a_page_that_is_wrong_is_refused(flow, hole, tmp_path, monkeypatch):
    monkeypatch.setattr(
        play, "unpack", lambda numbers, top: 0.97 * (numbers / 255.0) ** 2
    )
    with pytest.raises(ValueError, match="wrong"):
        play.World(flow).share(tmp_path / "golf.html", hole)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node, to run the page")
def test_page_says_what_the_core_says(page, flow, hole, tmp_path):
    """Run the arithmetic of the page itself, for the same shots."""
    core = re.search(r'<script id="core">(.*?)</script>', page, re.DOTALL)[1]
    data = re.search(r'<script id="data">(.*?)</script>', page, re.DOTALL)[1]
    grid, shots = flow.forcing, []
    for layer, lat, lon in SHOTS:
        row = int(abs(grid.latitude.values - lat).argmin())
        column = int(abs(grid.longitude.values - lon).argmin())
        shots.append(
            (layer * grid.sizes["latitude"] + row) * grid.sizes["longitude"] + column
        )
    script = tmp_path / "page.js"
    script.write_text(
        core + data + "const SHOTS = " + json.dumps(shots) + """;
        openMoves(PACKED, ABOUT).then(world => {
          console.log(JSON.stringify(ABOUT.courses.map(c => {
            const mask = new Uint8Array(world.m); c.hole.forEach(k => mask[k] = 1);
            const chance = world.chances(mask, c.start, c.stop);
            return SHOTS.map(cell => {
              const end = world.shoot(cell, c.start, c.stop).at(-1);
              return [total(end.rain, mask), chance[cell], total(end.rain) + total(end.air) + end.edge];
            });
          })));
        });"""
    )  # fmt: skip
    run = subprocess.run(["node", script], capture_output=True, text=True, check=True)
    error = json.loads(data.split("const ABOUT = ")[1].split(", PACKED")[0])["error"]
    assert 0 < error < play.MOST_ERROR
    corner = wam.region([8, 45, 10, 48], flow.forcing)
    holes = [
        (hole, 0, SHOTS),
        (corner, 5, SHOTS[2:3]),
    ]  # each shot of the second takes a run
    for (target, start, spots), found in zip(holes, json.loads(run.stdout)):
        for score, chance, all_water in found:
            assert score == pytest.approx(chance, abs=1e-12)
            assert all_water == pytest.approx(1, abs=1e-12)
        for spot in spots:
            expected = score_of_core(flow, target, spot, start)
            assert (
                abs(found[SHOTS.index(spot)][0] - expected) <= error * 1.001
            )  # as promised
