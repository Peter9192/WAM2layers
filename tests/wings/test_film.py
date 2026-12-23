"""The film and its page: every change has a name, and the page shows the film's own numbers."""

import numpy as np
import pytest

import wam2layers as wam
from wam2layers.wings import film as cinema
from wam2layers.wings.page import packed, packed_whole, toys, unpacked

DATA = "tests/test_data/"
DAY = DATA + "verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"


@pytest.fixture(scope="module")
def flow():
    forcing = wam.open_forcing(DAY).isel(time=slice(17, None))
    return wam.Flow(forcing, keep=True)


@pytest.fixture(scope="module")
def rhine(flow):
    return wam.region(DATA + "region_rhine.nc", flow.forcing)


@pytest.fixture(scope="module", params=["rain", "evaporation"])
def film(flow, rhine, request):
    return cinema.record(flow, **{request.param: rhine})


def test_every_change_has_a_name(film):
    most = film.after.max()
    gap = film.after - film.before - sum(film.parts.values())
    assert abs(gap).max() < 1e-12 * most
    for name in film.processes:
        if name == "unexplained" and not film.backward:
            assert (film.change(name) == 0).all()  # forward, the tag stays behind
        else:
            assert abs(gap + film.change(name)).max() > 1e-6 * most, name


def test_same_as_track(film, flow, rhine):
    tag = "rain" if film.backward else "evaporation"
    output = flow.track(**{tag: rhine})
    np.testing.assert_allclose(film.found, output.found * output.area, rtol=1e-9)
    np.testing.assert_allclose(film.after[-1], output.in_air, rtol=1e-9)
    np.testing.assert_allclose(film.total, wam.budget(output).tagged, rtol=1e-9)


def test_times(film, flow):
    first, last = (flow.forcing.time.values[i] for i in (0, -1))
    ends = (last, first) if film.backward else (first, last)
    assert (film.times[0], film.times[-1]) == ends
    assert len(film.times) == len(film.states)
    assert abs(film.states[0]).max() == 0


def test_bookkeeping_of_a_cell(film):
    cell = film.at("20:00").cell(latitude=50.1, longitude=5.9)
    assert (film.flow.forcing.latitude[cell.row], cell.layer) == (50, 0)
    text = cell.explain()
    numbers = [
        float(x.split()[-1])
        for x in text.splitlines()
        if "it had" in x or "it has" in x
    ]
    at = cell.step, 0, cell.row, cell.column
    np.testing.assert_allclose(numbers, [film.before[at], film.after[at]], atol=1e-5)
    with pytest.raises(ValueError, match="03:00"):
        film.at("03:00")


@pytest.mark.parametrize("name", wam.PROCESSES)
def test_code_of_a_process(name):
    """If make_moves changes, the film must not show the wrong lines."""
    marks = {
        "wind": "np.maximum(rest, 0)", "exchange": "np.cumsum(need", "mixing": "mixing * abs(net)",
        "rain": "rains = ", "evaporation": "evaporates[0] = evaporation", "edge": "edge_out[last]",
        "unexplained": "rest = after - before",
    }  # fmt: skip
    text = cinema.code(name)
    assert marks[name.split()[0]] in text
    assert len(text.splitlines()) <= 12
    compile(text, name, "exec")


def test_drops_make_the_map(film):
    few, many = (film.drops(n, seed=1) for n in (3_000, 100_000))
    errors = [wam.misplaced(x.found, film.found) for x in (few, many)]
    assert errors[1] < 0.3
    assert errors[0] > 3 * errors[1]
    noise = np.sqrt(film.total / film.found.sum() / 100_000)  # of a count this large
    assert abs(many.found.sum() / film.found.sum() - 1) < 4 * noise
    air = (film.after[-1].sum(0) * film.flow.area).sum() / film.total
    assert abs(many.weight[-1].sum() / 100_000 - air) < 0.02
    weights = many.weight[many.weight > 0]
    assert weights.max() > 1 if film.backward else (weights == 1).all()


def test_path_of_a_drop(film):
    drops = film.drops(500, seed=2)
    some = drops.sample(50)
    assert some.path.shape == (len(film.states), 50)
    shape = film.states.shape[1:]
    for path in some.path.T:
        seen = np.flatnonzero(path >= 0)
        assert len(seen) == seen[-1] - seen[0] + 1  # no gaps
        steps = np.diff(np.stack(np.unravel_index(path[seen], shape)), axis=1)
        assert (abs(steps).sum(0) <= 1).all()  # to a neighbour, or it stays
    assert set(drops.end) <= {"found", "edge", "unexplained", "in_air"}


def test_overview(flow, rhine):
    film = cinema.record(flow, rain=rhine)
    times, air, found, sums = cinema.overview(flow, rhine, every=2)
    assert len(times) == 4  # 6 hours
    np.testing.assert_allclose(air[-1], film.states[-1].sum(0), atol=1e-6 * air.max())
    np.testing.assert_allclose(
        found[-1], film.found / flow.area, atol=1e-6 * found.max()
    )
    assert (
        abs(sum(sums[-1][k] for k in ("found", "edge", "in_air", "unexplained")) - 1)
        < 1e-9
    )


def test_packing():
    values = np.random.default_rng(1).normal(size=(5, 3, 4))
    pack = packed(values)
    assert abs(unpacked(pack) - values).max() <= 0.501 * pack["unit"]
    whole = np.array(
        [[32767, -32767], [-32767, 32767], [0, 1]]
    )  # differences wrap around
    np.testing.assert_array_equal(unpacked(packed_whole(whole)), whole)
    with pytest.raises(ValueError):
        packed_whole([40000])


@pytest.fixture(scope="module")
def story(flow, rhine, tmp_path_factory):
    from wam2layers.wings.page import story

    film = cinema.record(flow, rain=rhine)
    save = tmp_path_factory.mktemp("page") / "story.html"
    return film, story({"mixing 3": film}, film.drops(40), save=save)


def test_page_shows_the_film(story):
    film, page = story
    shown = page.read_back()["mixing 3"]
    np.testing.assert_allclose(shown.after, film.after, atol=page.rounding)
    np.testing.assert_allclose(
        shown.found * film.flow.area, film.found, atol=film.found.max() / 1e4
    )
    for name in film.processes:
        np.testing.assert_allclose(
            shown.change(name),
            film.change(name),
            atol=abs(film.change(name)).max() / 7e3,
        )
    assert page.rounding < 1e-3 * film.after.max()


def test_page_loads_nothing(story):
    page = story[1]
    assert page.links_to_load == []
    text = page.path.read_text()
    for bad in (
        '<script src="https://x.nl/a.js"></script>',
        "<link rel=stylesheet href=a.css>",
    ):
        page.path.write_text(text.replace("<main>", bad + "<main>"))
        assert page.links_to_load
    page.path.write_text(text)


def test_page_in_a_browser(story):
    """The table in the page has the numbers of the film. Needs `pip install playwright`."""
    browsers = pytest.importorskip("playwright.sync_api")
    film, page = story
    with browsers.sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(
            offline=True, viewport=dict(width=390, height=800)
        )
        view, errors = context.new_page(), []
        view.on("pageerror", lambda error: errors.append(error))
        view.goto(page.url)
        view.wait_for_selector("html[data-ready]")
        assert view.evaluate("document.documentElement.scrollWidth") <= 390
        view.evaluate("""() => { const e = document.querySelector("#film input[type=range]");
            e.value = 9; e.dispatchEvent(new Event("input")); }""")
        box = view.locator("#film canvas.high").bounding_box()
        row, column = 20, 15
        view.locator("#film canvas.high").click(
            position=dict(
                x=(column + 0.5) / 41 * box["width"], y=(row + 0.5) / 41 * box["height"]
            )
        )
        shown = [float(x) for x in view.locator("#film td.n").all_inner_texts()]
        view.click("#film .play")
        view.wait_for_function(
            """+document.querySelector("#film input[type=range]").value > 10"""
        )
        browser.close()
    at = 9, 1, row, column
    expected = [
        film.before[at],
        *(film.change(n)[at] for n in film.processes),
        film.after[at],
    ]
    np.testing.assert_allclose(shown, expected, atol=2e-4)
    assert max(abs(np.array(expected[1:-1]))) > 1e-3  # there was something to see
    assert not errors


def test_page_opens_with_something_to_see(story):
    browsers = pytest.importorskip("playwright.sync_api")
    with browsers.sync_playwright() as p:
        browser = p.chromium.launch()
        for motion in ("no-preference", "reduce"):
            view = browser.new_context(offline=True, reduced_motion=motion).new_page()
            view.goto(story[1].url)
            view.wait_for_selector("html[data-ready]")
            at = lambda: int(view.input_value("#film input[type=range]"))  # noqa: B023
            opening = at()
            view.wait_for_timeout(500)
            assert at() == opening > 0  # nothing plays by itself
            shown = [float(x) for x in view.locator("#film td.n").all_inner_texts()]
            assert shown[0] > 0.01 and sum(x != 0 for x in shown[1:-1]) >= 4
            view.click("#film .play")
            view.wait_for_timeout(200)
            assert at() < opening  # from the beginning
            view.click("#film .play")
            view.click("#film .one")
            here = at()
            view.wait_for_timeout(700)
            assert (at() == here) == (motion == "reduce")
        browser.close()


def test_row_of_cells():
    rows = toys.row_of_cells()
    np.testing.assert_allclose(rows["0.25"][2][2:6], [4.5, 3, 0.5, 0], atol=1e-9)
    np.testing.assert_allclose(rows["1"][8][10], 8, atol=1e-6)


def test_vanishing():
    """Each rule is right in one case, and wrong in the other."""
    cases = toys.vanishing()
    for case, right, wrong in (
        ("noise", "stays", "leaves"),
        ("leak", "leaves", "stays"),
    ):
        rows = cases[case]
        np.testing.assert_allclose(rows[right], rows["truth"], atol=1e-9)
        assert abs(rows[wrong] - rows["truth"])[-1] > 2


def test_both_ways():
    both = toys.both_ways()
    np.testing.assert_allclose([both["forward"], both["backward"]], 1 / 5)
    np.testing.assert_allclose([both["version 3"], both["appeared"]], [4 / 10, 2])
