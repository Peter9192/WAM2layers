"""The table of all cells against the core: the same questions, asked one at a time."""

from pathlib import Path

import numpy as np
import pytest

import wam2layers as wam

pytest.importorskip("numba")
from wam2layers.wings import every_pixel

DATA = Path(__file__).parents[1] / "test_data"


def weather(wraps, layers):
    """Six hours that differ in every cell; east, west, up and down."""
    r = np.random.default_rng(4)
    longitude = np.arange(-180, 180, 30.0) if wraps else np.arange(0, 60, 5.0)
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
    while not every_pixel.prepare(forcing, folder, seconds=0):
        calls += 1
    assert calls == 6  # it stops and goes on
    while not every_pixel.make(folder, block=40, most=1):
        pass
    every_pixel.turn(folder)
    return wam.Flow(forcing, keep=True), every_pixel.Table(folder)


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
    other = wam.track(flow.forcing, rain=region(flow), mixing=0)
    want = (other.found * other.area).values
    found, _ = table.origin(region(flow).values)
    assert abs(found - want).max() > 1e-3 * want.max()
