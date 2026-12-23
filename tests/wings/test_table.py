"""The second opinion: the table gives the numbers of the core, and notices if the core changes."""

import ast
import io
import tokenize
from pathlib import Path

import numpy as np
import pytest

import wam2layers as wam
from wam2layers.wings import repair, second_opinion, table

DATA = Path("tests/test_data")
DAYS = {  # stored layers: the day, what to tag
    "2022-08-31": "rain",
    "2020-01-01": "rain",
    "1979-07-01": "evaporation",
}


@pytest.fixture(scope="module")
def repaired():
    return second_opinion.exam.copy(*second_opinion.REPAIR)


@pytest.mark.parametrize("day", DAYS)
def test_real_weather(day):
    """With the usual mixing, the limit on mixing never matters here."""
    forcing = wam.open_forcing(
        DATA / f"verify_output/preprocessed_data/{day}_fluxes_storages.nc"
    )
    assert second_opinion.difference(forcing) < 1e-12


@pytest.mark.parametrize("case", second_opinion.CASES)
def test_rough_weather(case, repaired):
    assert second_opinion.difference(second_opinion.CASES[case](), repaired) < 1e-12


def test_the_one_difference():
    """The core swaps more than complete mixing. If this fails, the petition went in: then remove
    REPAIR, and compare with the core itself."""
    assert 1e-6 < second_opinion.difference(second_opinion.rough()) < 1e-2


def test_notices_mistakes():
    names = {
        "exchange turned",
        "south wind halved",
        "backward: wrong water",
        "tag of the wrong hour",
    }
    mistakes = [m for m in second_opinion.exam.MISTAKES if m.name in names]
    assert len(mistakes) == 4
    assert second_opinion.missed(mistakes) == []


def test_every_table_adds_up():
    forcing = second_opinion.rough(layers=4)
    n = forcing.water[0].size
    for start, end, kg in table.tables(forcing, 0):
        assert kg.min() >= 0
        assert (np.bincount(start, kg)[:n] > 0).all()
    # The first table starts with the water of the first time, the last one ends with the next
    area = wam.Flow(forcing).area
    steps = table.tables(forcing, 0)
    for which, time, (*places, kg) in ((0, 0, steps[0]), (1, 1, steps[-1])):
        water = (forcing.water[time].values * area).ravel()
        np.testing.assert_allclose(
            np.bincount(places[which], kg)[:n], water, rtol=1e-12
        )


def test_too_much_wind_stops():
    forcing = wam.made_up(
        hours=1, latitude=(0.1, 0.0), longitude=np.arange(3) / 10, east=2000
    )
    with pytest.raises(ValueError, match="too long"):
        table.tables(forcing, 0)


def test_100_lines_of_code():
    text = Path(table.__file__).read_text()
    docs = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Module | ast.FunctionDef) and ast.get_docstring(node):
            docs |= set(range(node.body[0].lineno, node.body[0].end_lineno + 1))
    layout = {
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
    }
    tokens = tokenize.generate_tokens(io.StringIO(text).readline)
    lines = {t.start[0] for t in tokens if t.type not in layout | {tokenize.ENDMARKER}}
    assert len(lines - docs) <= 100
    assert "wam2layers" not in "".join(x for x in text.splitlines() if "import" in x)


# The other rule


def test_repair_is_never_negative():
    right, wrong = repair.CASES["half of the rain missing"]
    result = repair.compare(right, wrong, [300e3])
    truth, net, ours = (result[x] for x in ("truth", "net", "repair 300 km"))
    assert net[0] > 100 and net[3] < 0  # more is found than there was
    assert min(ours[:4]) > -1e-9 and abs(ours[0] - truth[0]) < 0.1


def test_net_wins_with_noise():
    result = repair.compare(*repair.CASES["every hour 2% noise in the water"], [300e3])
    assert result["net"][4] < 0.2 < result["repair 300 km"][4] < 3


def test_repair_keeps_both_directions_equal():
    forcing = wam.open_forcing(
        DATA / "verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
    )
    flow = repair.Repaired(forcing, keep=True)
    here, there = (
        wam.region([0, 48, 6, 52], forcing),
        wam.region([4, 47, 8, 51], forcing),
    )
    back, on = flow.track(rain=there), flow.track(evaporation=here)
    a, b = (float((x.found * y * x.area).sum()) for x, y in ((back, here), (on, there)))
    assert a > 0 and abs(a / b - 1) < 1e-12
    kg = wam.budget(back)
    assert (
        abs(float((kg.found + kg.edge + kg.in_air + kg.unexplained) / kg.tagged) - 1)
        < 1e-12
    )
    assert kg.vanished == 0
    assert kg.unexplained < wam.budget(wam.track(forcing, rain=there)).unexplained
