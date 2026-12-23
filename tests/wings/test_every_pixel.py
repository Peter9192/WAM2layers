"""The table of all cells against the core: the same questions, asked one at a time."""

import numpy as np
import pytest

import wam2layers as wam

pytest.importorskip("numba")
from wam2layers.wings import every_pixel

STEP = 400  # s, so 9 steps per hour


def weather(wraps, layers):
    """Six hours that differ in every cell; east, west, up and down."""
    r = np.random.default_rng(4)
    longitude = np.arange(-180, 180, 30.0) if wraps else np.arange(0, 65, 5.0)
    latitude = np.arange(40, 0, -5.0)
    size = (7, layers, len(latitude), len(longitude))
    forcing = wam.made_up(
        6,
        latitude,
        longitude,
        water=20 / layers,
        east=0,
        north=0,
        rain=0,
        evaporation=0,
    )
    forcing = (
        forcing.isel(layer=[0] * layers)
        .assign_coords(layer=range(layers))
        .copy(deep=True)
    )
    for name, middle, spread in (
        ("water", 10, 2),
        ("east", 20, 150),
        ("north", 0, 150),
    ):
        forcing[name] = (
            forcing[name].dims,
            r.normal(middle, spread, size).clip(1 if name == "water" else None),
        )
    for name in ("rain", "evaporation"):
        forcing[name] = (forcing[name].dims, r.uniform(0, 2e-4, (7, *size[2:])))
    return forcing


@pytest.fixture(scope="module", params=[(False, 2), (True, 2), (False, 3), (True, 1)])
def both(request, tmp_path_factory):
    forcing, folder = weather(*request.param), tmp_path_factory.mktemp("table")
    calls = 1
    while not every_pixel.prepare(forcing, folder, seconds=0, longest_step=STEP):
        calls += 1
    assert calls == 6  # it stops and goes on
    flow = wam.Flow(forcing, longest_step=STEP, keep=True)
    parts = [len(flow.moves(i)) for i in range(6)]
    assert any(n % every_pixel.PASS % 2 for n in parts), (
        "no pass with an odd number of steps"
    )
    # One group of tags, or more than one
    while not every_pixel.make(folder, block=40 if request.param[0] else 100, most=1):
        pass
    every_pixel.turn(folder)
    return flow, every_pixel.Table(folder)


def region(flow, seed=5):
    like = flow.forcing.rain.isel(time=0, drop=True)
    return like.copy(data=np.random.default_rng(seed).uniform(0, 1, like.shape))


def test_origin(both):
    """One backward run gives the same map and the same addresses as the table."""
    flow, table = both
    tag = region(flow)
    core = flow.track(rain=tag)
    found, kg = table.origin(tag.values)
    want = (core.found * core.area).values
    assert want.max() > 0
    np.testing.assert_allclose(found, want, atol=1e-5 * want.max())
    total = wam.budget(core)
    for mine, theirs in dict(rain="tagged", edge="edge", air="in_air", appeared="appeared",
                             vanished="vanished", found="found").items():  # fmt: skip
        assert kg[mine] == pytest.approx(float(total[theirs]), abs=1e-5 * kg["rain"]), (
            mine
        )


def test_fate(both):
    flow, table = both
    tag = region(flow, 6)
    core = flow.track(evaporation=tag)
    found, kg = table.fate(tag.values)
    want = (core.found * core.area).values
    np.testing.assert_allclose(found, want, atol=1e-5 * want.max())
    total = wam.budget(core)
    for mine, theirs in dict(
        evaporation="tagged", edge="edge", in_air="in_air"
    ).items():
        assert kg[mine] == pytest.approx(
            float(total[theirs]), abs=1e-5 * kg["evaporation"]
        )


def test_can_fail(both):
    """Other mixing or another season gives another table; the tests above would see it."""
    flow, table = both
    if len(flow.forcing.layer) == 1:
        return
    other = wam.track(flow.forcing, rain=region(flow), mixing=0, longest_step=STEP)
    want = (other.found * other.area).values
    found, _ = table.origin(region(flow).values)
    assert abs(found - want).max() > 1e-3 * want.max()


def test_page(both, monkeypatch):
    """The numbers inside the page, read back from the file, against the table."""
    import base64
    import json
    import re
    import zlib

    _, table = both
    monkeypatch.setattr(every_pixel, "MOST_BLOCKS", 8)  # so 4 x 4 cells together
    page = every_pixel.write_page(table).read_text()
    assert "/*DATA*/" not in page and "http" not in page.split("<script>")[0]
    data = json.loads(re.search(r"const DATA = (\{.*?\}), COAST", page).group(1))
    code = np.frombuffer(zlib.decompress(base64.b64decode(data["table"])), "u1")
    largest = np.frombuffer(base64.b64decode(data["largest"]), "f4")
    code = np.cumsum(
        code.reshape(int(len(code) ** 0.5), -1), axis=0, dtype="u1"
    ).ravel()
    share = np.where(code > 0, 10 ** ((code - 255.0) / 254 * data["decades"]), 0)
    kg = share.reshape(len(largest), -1) * largest[:, None]
    whole = every_pixel.coarse(table, 4)
    np.testing.assert_allclose(kg, whole, rtol=0.024, atol=2e-5 * whole.max())
    assert data["size"] == 4
    rows = every_pixel.blocks(table.evaporation, 4).size
    assert kg.shape == (rows, rows)
    assert len(data["grid"]["latitude"]) * len(data["grid"]["longitude"]) == rows
    # Blocks lose nothing, and block 1 is what we think it is
    assert whole.sum() == pytest.approx(table.open("forward").sum(dtype="f8"))
    region = np.zeros(table.shape)
    region[:4, 4:8] = 1
    found, _ = table.origin(region)
    np.testing.assert_allclose(
        whole[:, 1], every_pixel.blocks(found, 4).ravel(), rtol=1e-5
    )


def test_answer(both):
    """What the server gives for a box; a tiny box gives the nearest cell."""
    _, table = both
    y, x = table.latitude[3], table.longitude[5]
    one = every_pixel.answer(table, x, y, x, y)
    near = every_pixel.answer(table, x + 1, y + 1, x + 1.1, y + 1.1)
    assert one["cells"] == near["cells"] == 1 and one["origin"] == near["origin"]
    region = np.zeros(table.shape)
    region[3, 5] = 1
    assert one["went"]["found"] == pytest.approx(table.fate(region)[1]["found"])
