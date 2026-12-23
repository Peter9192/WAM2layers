"""The fast engine against moves.py, number by number, and: would we notice a mistake?"""

import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from wam2layers import moves as slow

fast = pytest.importorskip("wam2layers.wings.fast", exc_type=ImportError)
BOOKS = ("tagged", "found", "edge", "appeared", "vanished")


def random_moves(layers, wraps, seed=0, shape=(5, 7), dry=False):
    """Weather that never happens: every process works in every cell."""
    r = np.random.default_rng(seed)
    size = (layers, *shape)
    before, after = r.uniform(5, 20, size), r.uniform(5, 20, size)
    east = r.normal(0, 3, (*size[:2], size[2] + 1))
    if wraps:
        east[..., 0] = east[..., -1]
    south = r.normal(0, 3, (layers, shape[0] + 1, shape[1]))
    rain, evaporation = r.uniform(0, 1, (2, *shape))
    if dry:  # a column without water
        before[:, 2, 3] = after[:, 2, 3] = 0
        rain[2, 3] = evaporation[2, 3] = 0
    return slow.make_moves(
        before, after, east, south, rain, evaporation, wraps=wraps, seconds=600
    )


CASES = [
    (layers, wraps, dry, tags)
    for layers in (1, 2, 5)
    for wraps in (False, True)
    for dry in (False, True)
    for tags in (1, 9)
]


def difference(engine, cases=CASES, threads=1):
    """The largest difference with moves.py, in all numbers that a step gives."""
    worst = 0.0
    for case in cases:
        layers, wraps, dry, tags = case
        moves = random_moves(layers, wraps, dry=dry)
        r = np.random.default_rng(1)
        share, tag = (
            r.uniform(0, 1, (*size, tags)) for size in ((layers, 5, 7), (5, 7))
        )
        for name in ("forward", "backward"):
            start = share * moves.kept[..., None] if name == "forward" else share
            results = []
            for module in (slow, engine):
                books = {b: np.full((5, 7, tags), 0.5) for b in BOOKS}
                new = getattr(module, name)(moves, start.copy(), tag, books)
                results.append([new, *books.values()])
            for one, other in zip(*results):
                assert one.shape == other.shape
                gap = abs(one - other).max() / max(1, abs(one).max())
                worst = max(worst, gap if np.isfinite(gap) else np.inf)
    return worst


def test_equal():
    assert difference(fast) < 1e-13


def test_the_weather_uses_everything():
    """Otherwise the test above could pass without looking at a process."""
    moves = random_moves(5, wraps=True)
    for axis, on, back in moves.between.values():
        assert (on > 0).sum() > 10 and (back > 0).sum() > 10
        assert np.roll(on, 1, axis).max() > 0
    for name in ("rain", "evaporation", "edge_out", "edge_in", "appeared", "vanished"):
        assert (getattr(moves, name) > 0).any(), name
    around = moves.between["wind east-west"]
    assert (around[1][..., -1] > 0).any() and (around[2][..., -1] > 0).any()


def test_threads():
    """Many tags, so on several threads; all tags at once equal the tags one by one."""
    moves = random_moves(2, wraps=True, shape=(12, 40))
    share = np.random.default_rng(2).uniform(0, 1, (2, 12, 40, 200))
    books = [{b: np.zeros((12, 40, n)) for b in BOOKS} for n in (200, 1)]
    tag = np.random.default_rng(3).uniform(0, 1, (12, 40, 200))
    assert share.size > 4 * fast.WORK
    new = fast.backward(moves, share, tag, books[0])
    one = fast.backward(moves, share[..., 7:8], tag[..., 7:8], books[1])
    np.testing.assert_allclose(new[..., 7:8], one, rtol=1e-13)
    for name in BOOKS:
        np.testing.assert_allclose(books[0][name][..., 7:8], books[1][name], rtol=1e-13)


def test_changed_moves():
    """A wing may change the moves; the arrays that are kept must not be the old ones."""
    moves = random_moves(2, wraps=False)
    fast.arrays(moves, False)
    other = replace(moves, rain=0 * moves.rain)
    assert fast.arrays(other, False)[1][0].max() == 0


MISTAKES = [  # (right, wrong) lines in fast.py
    ("moves.kept - moves.rain - moves.edge_out", "moves.kept - moves.rain"),
    ("moves.kept - moves.rain - moves.edge_out", "moves.before - moves.rain - moves.edge_out"),
    ("moves.kept - moves.rain - moves.edge_out", "moves.kept - moves.edge_out"),
    ("AXES = (UP, SOUTH, EAST)", "AXES = (UP, EAST, SOUTH)"),
    ("(p[0] for p in pairs)", "(p[0] for p in pairs[:1])"),
    ("(p[1] for p in pairs)", "(p[1] for p in pairs[:1])"),
    ("np.zeros_like(stay)), 1, axis)", "np.zeros_like(stay)), -1, axis)"),
    ("stay = stay - on - off", "stay = stay - on"),
    ("[off * per_kg, on * per_kg]", "[on * per_kg, off * per_kg]"),
    ("np.roll(on * per_kg, 1, axis)", "np.roll(on, 1, axis) * per_kg"),
    ("np.roll(off * per_kg, -1, axis)", "np.roll(off, -1, axis) * per_kg"),
    ("old = np.stack([moves.evaporation, moves.edge_in, moves.appeared])",
     "old = np.stack([moves.evaporation, moves.edge_out, moves.appeared])"),
    ("moves.edge_in, moves.appeared])", "moves.edge_in, moves.vanished])"),
    ("moves.rain * per_kg, moves.rain.sum(0)", "moves.rain * per_kg, moves.rain[0]"),
    ("enters, tagged = moves.rain * per_kg", "enters, tagged = moves.rain[::-1] * per_kg"),
    ("moves.evaporation, moves.evaporation.sum(0)", "moves.evaporation, moves.rain.sum(0)"),
    ("old[z - 1, m, n]", "old[z, m, n]"),
    ("old[(z + 1) % L, m, n]", "old[z, m, n]"),
    ("old[z, m - 1, n]", "old[z, m, n]"),
    ("old[z, (m + 1) % M, n]", "old[z, m, n]"),
    ("old[z, m, n - 1]", "old[z, m, max(n - 1, 0)]"),  # only around the earth
    ("old[z, m, (n + 1) % N]", "old[z, m, min(n + 1, N - 1)]"),
    ("add(out, enters[z, m, n], part)", "add(out, enters[0, m, n], part)"),
    ("books[k][m, n], leaves[k, z, m, n], here", "books[k][m, n], leaves[k, 0, m, n], here"),
    ("add(all_tagged[m, n], tagged[m, n], tag[m, n])", "pass"),
    ('books["vanished"], moves.vanished, new', 'books["vanished"], moves.vanished, old'),
]  # fmt: skip


@pytest.mark.parametrize("right, wrong", MISTAKES)
def test_notices(right, wrong):
    """Break one line, and the comparison must see it. Without a compiler: that is quicker."""
    text = Path(fast.__file__).read_text()
    assert text.count(right) == 1, f"The line changed: {right}"
    text = text.replace(right, wrong)
    text = text.replace("@numba.njit", "@plain").replace("numba.prange", "range")
    text = text.replace(
        "import numba\n", "import numba\ndef plain(**_): return lambda f: f\n"
    )
    broken = types.ModuleType("wam2layers.wings.broken")
    broken.__package__ = "wam2layers.wings"
    exec(compile(text, "broken fast.py", "exec"), broken.__dict__)  # noqa: S102
    some = [(2, False, False, 1), (5, True, True, 1), (1, True, False, 1)]
    assert difference(broken, some) > 1e-6


def test_notices_nothing_if_nothing_is_broken():
    """The uncompiled copy with a harmless change is equal, so the test above means something."""
    with pytest.raises(AssertionError):
        test_notices("import numpy as np", "import numpy as np  # harmless")


def test_whole_run(tmp_path):
    """A real day, both directions, through Flow.track."""
    import xarray as xr

    import wam2layers as wam

    data = Path(__file__).parents[1] / "test_data"
    day = data / "verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
    flow = wam.Flow(wam.open_forcing(day), keep=True)
    rhine = wam.region(data / "region_rhine.nc", flow.forcing)
    for question in ({"rain": rhine}, {"evaporation": rhine}):
        a, b = (flow.track(**question, engine=e, every="6h") for e in (None, fast))
        assert (a.attrs["engine"], b.attrs["engine"]) == ("moves", "fast")
        xr.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)
