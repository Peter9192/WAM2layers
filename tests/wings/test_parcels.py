"""Known answers for the parcels, and a list of mistakes that they must notice.

The parcels are made to disagree with the core if one of the two is wrong, so nothing here takes its
answer from the core, except the last test.
"""

import ast
import types
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import wam2layers as wam
from wam2layers.wings import parcels

DATA = "tests/test_data/"
SOURCE = Path(parcels.__file__).read_text()
KM = 1000 / (np.deg2rad(1) * 6.371e6)  # degrees at the equator
DAY = 86400


def coast(p):
    """Steady wind, rain equal to evaporation: the part from land is 1 - exp(-E x / F)."""
    rate, water, wind = 4 / DAY, 25.0, 10.0
    places = np.arange(20) * 150 * KM
    weather = wam.made_up(
        480,
        longitude=places,
        water=water,
        east=wind,
        rain=rate,
        evaporation=rate,
        every=6,
    )
    x = (np.arange(20) + 0.5) * 150e3
    theory = 1 - np.exp(-rate * x / (water * wind))
    output = p.track(weather, evaporation=1, number=20_000)
    assert abs(output.in_air.values.squeeze() / water - theory).mean() < 0.01
    # And back from the rain far inland, on the last day
    late = xr.zeros_like(weather.rain)
    late[-4:, 0, 15] = 1
    kg = wam.budget(p.track(weather, rain=late, number=20_000))
    assert abs(kg.found / kg.tagged - theory[15]) < 0.01
    assert abs(kg.edge / kg.tagged - (1 - theory[15])) < 0.01


def journey(p):
    """In an even wind a cloud keeps its size and arrives in time: nothing is smeared."""
    weather = wam.made_up(
        11, latitude=np.arange(20, -21, -1) * 100 * KM, longitude=np.arange(41) * 100 * KM,
        water=20, east=20, north=10, rain=1e-9, evaporation=1e-9,
    )  # fmt: skip
    for kind, there in (("evaporation", 1), ("rain", -1)):
        tag = xr.zeros_like(weather.rain)
        tag[1 if there == 1 else -1, 20, 20] = 1
        kg = p.track(weather, **{kind: tag}, number=20_000).in_air.values.squeeze()
        rows, columns = np.indices(kg.shape)
        east, north = ((a * kg).sum() / kg.sum() for a in (columns - 20, 20 - rows))
        hours = 10.5  # on average from the middle of the first hour
        assert abs(east - there * hours * 3600 * 20 / 1e5) < 0.03
        assert abs(north - there * hours * 3600 * 10 / 1e5) < 0.03
        width = ((columns - 20 - east) ** 2 * kg).sum() / kg.sum()
        # 7.2 to 7.92 cells further east: 44% arrives in the 7th cell and the rest in the 8th
        assert abs(width - 0.44 * 0.56) < 0.01


def squeeze(p):
    """Wind that slows down in a cell: the time to cross it has a logarithm in it."""
    low, high, x = np.array([2.0]), np.array([1.0]), np.array([0.0])
    t, speed = p.time_to_side(x, low, high)
    assert np.allclose([t[0], speed[0]], [np.log(2), 2])
    assert np.allclose(p.path(x, low, high, t), 1) and np.allclose(
        p.path(x, low, high, t / 2), 2 - 2**0.5
    )
    assert np.isinf(p.time_to_side(x, low, -high)[0])  # turns around before the side


def column(p):
    """Two layers without wind, 10 kg each; water evaporates below and rains from both."""
    rate = 10 / DAY
    for mixing in (0, 2):
        weather = wam.made_up(
            48, longitude=range(3), water=[10, 10], rain=rate, evaporation=rate
        )
        # Half of the rain comes from above, so rate / 2 goes up, and the draughts go both ways
        up, down = rate * (0.5 + mixing / 2) / 10, rate * mixing / 2 / 10
        gone = rate / 2 / 10
        below, above, steps = 0.0, 0.0, 20_000
        dt = 48 * 3600 / steps
        for _ in range(steps):
            below, above = (
                below + dt * (rate - below * (up + gone) + above * down),
                above + dt * (below * up - above * (down + gone)),
            )
        got = p.track(weather, evaporation=1, number=20_000, mixing=mixing).in_air.mean(
            ("latitude", "longitude")
        )
        assert np.allclose(got, [below, above], atol=0.12), mixing


def upside_down(p):
    """Backward, the source of the upper layer lies below, and rain comes from both layers."""
    weather = wam.made_up(
        24, longitude=range(3), water=[5, 15], rain=10 / DAY, evaporation=10 / DAY
    )
    last = xr.zeros_like(weather.rain)
    last[-1] = 1
    # In the last hour a quarter of the rain came from below; no draughts, so 7.5 mm/day goes up
    # through the border. A parcel above comes down with 7.5 / 15 per day, and leaves below with 10 / 5.
    a, b, t = 7.5 / 15 / DAY, 10 / 5 / DAY, 23.5 * 3600
    above = 0.75 * np.exp(-a * t)
    below = 0.25 * np.exp(-b * t) + 0.75 * a / (b - a) * (
        np.exp(-a * t) - np.exp(-b * t)
    )
    output = p.track(weather, rain=last, number=40_000, mixing=0)
    kg = (output.in_air * output.area).sum(("latitude", "longitude")) / (
        output.tagged * output.area
    ).sum()
    assert np.allclose(kg, [below, above], atol=0.01)


def leak(p):
    """Net: what appears takes its part; what vanishes leaves its tag, so parcels get heavier."""
    for rain, evaporation, gain in ((10, 0, 10), (5, 15, -10)):
        weather = wam.made_up(
            24,
            longitude=range(3),
            water=20,
            rain=rain / DAY,
            evaporation=evaporation / DAY,
        )
        last = xr.zeros_like(weather.rain)
        last[-1] = 1
        kg = wam.budget(p.track(weather, rain=last, number=5000))
        stays = np.exp(-(evaporation + gain) / 20 * 23.5 / 24)
        assert np.isclose(kg.in_air / kg.tagged, stays, rtol=1e-3)
        assert np.isclose(
            kg.unexplained / kg.tagged,
            (1 - stays) * gain / (evaporation + gain),
            rtol=1e-3,
        )
        assert (kg.appeared > 0) == (gain > 0) and (kg.vanished > 0) == (gain < 0)
        assert np.isclose(kg.found + kg.edge + kg.in_air + kg.unexplained, kg.tagged)
    # Forward nothing is unexplained: only rain takes
    kg = wam.budget(p.track(weather, evaporation=1, number=5000))
    assert (
        kg.appeared == 0
        and kg.vanished == 0
        and np.isclose(kg.found + kg.in_air, kg.tagged)
    )


def climbing_air(p):
    """Air rises through the border, but the water of both layers stays: draughts carry it back."""
    dims, size = ("time", "layer", "latitude", "longitude"), (2, 2, 1, 3)
    weather = wam.made_up(1, longitude=range(3), water=[15, 5])
    air, wind = np.full(size, 5000.0), np.zeros(size)
    air[1, 0] -= 36  # kg m-2 in an hour, 0.01 per second
    air[1, 1] += 36
    weather = weather.assign(
        air=(dims, air), air_east=(dims, wind), air_north=(dims, wind)
    )
    now = p.Weather(weather, 2, "air").between(0, 0.5, False)
    jumps = now.table.reshape(2, 1, 3, -1)[..., [p.UP, p.DOWN]]
    carried = 0.01 * 15 / 5000  # kg of water m-2 s-1
    assert np.allclose(jumps[0, 0, :, 0], carried / 15, rtol=0.01)  # up from below
    assert np.allclose(
        jumps[1, 0, :, 1], carried / 5, rtol=0.01
    )  # and as much down again
    none = p.Weather(weather.assign(air=(dims, 0 * air + 5000)), 2, "air").between(
        0, 0.5, False
    )
    assert not none.table.any()
    # With rain and evaporation some water has to go up; the air carries more
    rate = carried / 2
    wet = weather.assign({n: weather.rain * 0 + rate for n in ("rain", "evaporation")})
    net = rate / 4  # a quarter of the rain comes from above
    assert np.isclose(p.mixing_by_air(wet, 2)[0], (carried - net) / net, rtol=0.01)


ANSWERS = [coast, journey, squeeze, column, upside_down, leak, climbing_air]
MISTAKES = {  # name: (right, wrong)
    "backward wind forward": ("x, y, up, down = -x, -y, down, up", "x, y, up, down = x, y, down, up"),
    "layers upside down backward": ("= -x, -y, down, up", "= -x, -y, up, down"),
    "north is south": ("y = -(y[:, :-1] + y[:, 1:]) / 2", "y = (y[:, :-1] + y[:, 1:]) / 2"),
    "path straight": ("t = distance / speed * np.where(abs(bend) > 1e-9, np.log1p(bend) / bend, 1)", "t = distance / speed"),
    "always up": ("* jumps < now[:, UP]", "* jumps < 9"),
    "no jumps": ("jumps = now[:, UP] + now[:, DOWN]", "jumps = 0 * now[:, UP]"),
    "no draughts": ("draught = self.mixing * abs(down)", "draught = 0 * abs(down)"),
    "draughts one way": ("np.maximum(down, 0) + draught", "np.maximum(down, 0)"),
    "rain from below only": ("(rng.random(n) > self.share[:, columns]).sum(0)", "0 * columns"),
    "evaporation twice": ("source[0] += evaporation", "source[0] += 2 * evaporation"),
    "vanished water takes its tag": ("ground, rest = rain * share, 0 * rest", "ground, rest = rain * share, -rest"),
    "parcels never heavier": ("(3, np.maximum(-now[:, REST], 0))", "(3, 0 * now[:, REST])"),
    "all born at the start": ("wait = (part + 1 - born[mine] * parts)", "wait = (part + 1 - 0 * born[mine] - part)"),
    "born in the middle of a cell": ("Parcels(cell, rng.random(n), rng.random(n)", "Parcels(cell, 0.5 + 0 * rng.random(n), rng.random(n)"),
    "air ignores where it comes from": ("np.where(wind > 0, (water / air)[1:], (water / air)[:-1])", "(water / air)[1:]"),
    "no way back for the air": ("np.maximum(other, 0) - np.maximum(down, 0)", "- np.maximum(down, 0)"),
}  # fmt: skip


@pytest.mark.parametrize("answer", ANSWERS, ids=lambda f: f.__name__)
def test_known_answer(answer):
    answer(parcels)


@pytest.mark.parametrize("name", MISTAKES)
def test_mistake_is_noticed(name):
    right, wrong = MISTAKES[name]
    assert SOURCE.count(right) == 1, "this line has changed: update the list"
    broken = types.ModuleType("broken")
    broken.__file__ = parcels.__file__
    exec(SOURCE.replace(right, wrong), vars(broken))  # noqa: S102
    for answer in ANSWERS:
        try:
            answer(broken)
        except Exception:  # noqa: BLE001 any failure will do
            return
    raise AssertionError(f"no known answer notices: {name}")


def test_shares_no_code():
    for node in ast.walk(ast.parse(SOURCE)):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0 and not node.module.startswith("wam2layers")
        if isinstance(node, ast.Import):
            assert not any(n.name.startswith("wam2layers") for n in node.names)


@pytest.fixture(scope="module")
def rhine():
    forcing = wam.open_forcing(DATA + "verify_output/preprocessed_data/2022-08-31*.nc")
    return forcing, wam.region(DATA + "region_rhine.nc", forcing) * wam.during(
        forcing, "2022-08-31T12"
    )


def test_chance_is_told(rhine):
    """Two seeds differ by as much as the sampling error says (times sqrt 2)."""
    a, b = (
        parcels.track(rhine[0], rain=rhine[1], number=20_000, seed=s) for s in (1, 2)
    )
    assert (
        0.7 < wam.misplaced(a, b) / np.hypot(a.sampling_error, b.sampling_error) < 1.4
    )


def test_both_ways(rhine):
    """From a box to the Rhine: the same water forward and backward, but for chance."""
    forcing, tag = rhine
    box = wam.region([5, 45, 10, 50], forcing)
    back = parcels.track(forcing, rain=tag, number=50_000)
    back = float((back.found * box * back.area).sum())
    # Forward doesn't count per hour, so take away what rains when nothing is tagged
    first = forcing.isel(time=slice(0, 13))
    whole, early = (
        parcels.track(f, evaporation=box, number=50_000) for f in (forcing, first)
    )
    region = tag.max("time")
    there = float(((whole.found - early.found) * region * whole.area).sum())
    assert back > 0 and abs(there / back - 1) < 0.05


def test_next_to_the_core(rhine):
    """The same assumptions give the same budget. The maps differ, by the smearing of the core."""
    forcing, tag = rhine
    mine, core = (
        parcels.track(forcing, rain=tag, number=50_000),
        wam.track(forcing, rain=tag),
    )
    a, b = wam.budget(mine), wam.budget(core)
    assert np.isclose(a.tagged, b.tagged)
    assert abs(a.found - b.found) / a.tagged < 0.003
    assert abs(a.unexplained - b.unexplained) / a.tagged < 0.01
    assert 0.08 < wam.misplaced(mine, core) < 0.14
