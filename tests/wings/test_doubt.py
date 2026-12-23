"""The range itself is tested: on storms with a known truth, and by being sure and wrong."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import wam2layers as wam
from wam2layers.wings import doubt

DATA = Path(__file__).parents[1] / "test_data"
WHY = "a test"


def assume(**changes):
    usual = dict(
        mixing=(3, (0, 10)),
        layers=(2, (2, 2)),
        longest_step=(600, (600, 600)),
        unexplained=("net", ("net", "net")),
        cells=(1, (1, 2)),
    )
    return doubt.Assumptions(
        **{n: doubt.Assume(*a, WHY) for n, a in (usual | changes).items()}
    )


@pytest.fixture(scope="module")
def rhine():
    forcing = wam.open_forcing(DATA / "verify_output/preprocessed_data/2022-08-31*.nc")
    rain = wam.region(DATA / "region_rhine.nc", forcing) * wam.during(
        forcing, "2022-08-31T12"
    )
    return forcing, rain


def in_box(run, storm):
    return float((run.found * run.area * storm.box).sum() / wam.budget(run).tagged)


# Winds to the east; and winds that turn with height, which moves water across the rows
SHEAR = dict(low=(5, 0), high=(15, 0))
TURN = dict(low=(5, 3), high=(12, -6), box=(9, -3, 13, 0))


@pytest.mark.parametrize("winds", [SHEAR, TURN], ids=["shear", "turn"])
def test_model_approaches_the_truth_with_finer_cells(winds):
    storm = doubt.storm(mixing=6, **winds)
    runs = [
        doubt.run(storm.forcing, rain=storm.rain, mixing=6, cells=k) for k in (1, 2, 4)
    ]
    errors = [abs(in_box(run, storm) - storm.truth) for run in runs]
    assert errors[0] > 1.5 * errors[1] > 2 * errors[2]
    assert errors[2] < 0.1 * storm.truth


@pytest.mark.parametrize("mixing", [0, 6, 10])
def test_range_contains_the_truth_only_with_the_smearing(mixing):
    storm = doubt.storm(mixing=mixing)
    question = dict(rain=storm.rain)
    with_cells = doubt.ask(storm.forcing, **question, assume=assume()).share(storm.box)
    assert with_cells.low <= storm.truth <= with_cells.high
    without = doubt.ask(storm.forcing, **question, assume=assume(cells=(1, (1, 1))))
    without = without.share(storm.box)
    assert (without.low <= storm.truth <= without.high) == (mixing == 6)


def test_sure_and_wrong_misses_the_truth():
    storm = doubt.storm(mixing=6)
    sure = assume().without_ranges(mixing=0)
    answer = doubt.ask(storm.forcing, rain=storm.rain, assume=sure)
    assert len(answer.runs) == 1
    assert answer.share(storm.box).high < storm.truth


def test_other_cells_keep_the_water(rhine):
    forcing, rain = rhine
    whole = wam.budget(wam.track(forcing, rain=rain))
    for cells in (2, 0.5):
        flow = doubt.Doubted(forcing, cells=cells)
        for a, b in zip(flow._at(5)[:1], flow.whole._at(5)[:1]):
            inner = b if cells > 1 else b[:, :40, :40]
            np.testing.assert_allclose(a.sum((1, 2)), inner.sum((1, 2)), rtol=1e-5)
        kg = wam.budget(doubt.run(forcing, rain=rain, cells=cells))
        np.testing.assert_allclose(kg.tagged, whole.tagged, rtol=1e-6)
        total = kg.found + kg.edge + kg.in_air + kg.unexplained
        np.testing.assert_allclose(total, kg.tagged, rtol=1e-9)
        # Smearing changes a little; a mistake in the fluxes gives far more unexplained water
        np.testing.assert_allclose(kg.appeared, whole.appeared, rtol=0.15)


def test_each_small_cell_gets_its_part_of_what_the_large_one_gains(rhine):
    flow = doubt.Doubted(rhine[0], cells=2)
    gains = []
    for f in (flow, flow.whole):
        _, east, south = f._at(3)
        gains.append(-np.diff(east) - np.diff(south, axis=1))
    small, large = gains
    np.testing.assert_allclose(
        small.reshape(2, 41, 2, 41, 2).sum((2, 4)), large, rtol=1e-6
    )
    per_area = small / flow.area
    np.testing.assert_allclose(
        per_area[:, ::2, ::2], per_area[:, 1::2, 1::2], rtol=1e-6
    )


def test_noise_has_the_size_of_what_the_data_do_not_explain(rhine):
    clean, noisy = doubt.Doubted(rhine[0]), doubt.Doubted(rhine[0], noise=1)

    def size(flow):
        rest = [
            sum(s.appeared - s.vanished for s in flow.moves(i)).sum(0)
            for i in range(23)
        ]
        return np.sqrt(np.mean(np.square(rest)))

    # Its own errors, and the same again for the water and the winds: sqrt(3) times as much
    assert 1.4 < size(noisy) / size(clean) < 2.0


def test_winds_for_give_the_gain():
    gain = np.random.default_rng(1).normal(size=(7, 9))
    east, south = doubt.winds_for(gain)
    east, south = np.pad(east, [(0, 0), (1, 1)]), np.pad(south, [(1, 1), (0, 0)])
    np.testing.assert_allclose(
        -np.diff(east) - np.diff(south, axis=0), gain - gain.mean()
    )


def test_spread_hides_missing_evaporation():
    """Half of the evaporation is missing in the data. Net says so; spread doesn't."""
    r = 10 / 86400
    forcing = wam.made_up(48, water=20.0, rain=r, evaporation=r / 2)
    kg = {
        rule: wam.budget(doubt.run(forcing, rain=1.0, unexplained=rule))
        for rule in ("net", "spread")
    }
    assert float(kg["net"].unexplained / kg["net"].tagged) > 0.15
    assert abs(float(kg["spread"].unexplained)) < 1e-6 * float(kg["spread"].tagged)
    for x in kg.values():
        total = x.found + x.edge + x.in_air + x.unexplained
        np.testing.assert_allclose(total, x.tagged, rtol=1e-9)
    assert kg["spread"].found > kg["net"].found


def test_combinations_reach_further_than_one_at_a_time(rhine):
    forcing, rain = rhine
    all_ends = assume(cells=(1, (1, 1)), unexplained=("net", ("net", "spread")))
    answer = doubt.ask(forcing, rain=rain, assume=all_ends)
    assert len(answer.runs) == 5
    alone = [doubt.part_found(doubt.run(forcing, rain=rain, **x))
             for x in (dict(mixing=0), dict(mixing=10), dict(unexplained="spread"))]  # fmt: skip
    assert answer.found.high > max(alone) + 1e-4
    causes = {c.name: c.moved for c in answer.causes}
    assert set(causes) == {"mixing", "unexplained"} and min(causes.values()) > 0.001


def test_answer_from_disk_is_the_same(rhine, tmp_path):
    forcing, rain = rhine
    question = dict(rain=rain, assume=assume(), folder=tmp_path)
    first = doubt.ask(forcing, **question).found
    files = {f: f.stat().st_mtime_ns for f in tmp_path.glob("*.nc")}

    def closed():
        raise AssertionError("the weather was opened again")

    again = doubt.ask({2: closed}, **question).found
    assert (first.low, first.high) == pytest.approx((again.low, again.high))
    assert files == {f: f.stat().st_mtime_ns for f in tmp_path.glob("*.nc")}


def test_what_is_refused(rhine):
    forcing, rain = rhine
    with pytest.raises(ValueError, match="mixing"):
        doubt.Assumptions(layers=doubt.Assume(2, (2, 8), WHY))
    with pytest.raises(ValueError, match="reason"):
        doubt.Assume(3, (0, 10), " ")
    with pytest.raises(ValueError, match="range"):
        doubt.Assume(3, None, WHY)
    answer = doubt.ask(forcing, rain=rain, assume=assume(layers=(2, (2, 8))))
    assert answer.untested == ["layers"] and "Not tried: other layers" in str(answer)
    with pytest.raises(TypeError):
        float(answer.found)
    with pytest.raises(ValueError, match="backward"):
        doubt.run(forcing, evaporation=1.0, unexplained="spread")


def test_important_cells():
    kg = np.array([[5.0, 1.0], [3.0, 1.0]])
    assert doubt.important(kg, 0.8).tolist() == [[True, False], [True, False]]
    assert xr.DataArray(doubt.important(kg, 1.0)).all()


def test_noise_and_steps_widen_the_range(rhine):
    forcing, rain = rhine
    question = dict(rain=rain)
    plain = doubt.ask(forcing, **question, assume=assume()).found
    for extra in (dict(noise=(0, (0, 1))), dict(longest_step=(600, (300, 1800)))):
        wider = doubt.ask(forcing, **question, assume=assume(**extra)).found
        assert wider.low < plain.low - 1e-6 and wider.high > plain.high + 1e-6


def test_causes_are_what_one_change_does(rhine):
    forcing, rain = rhine
    answer = doubt.ask(forcing, rain=rain, assume=assume(mixing=(0, (0, 10))))
    a, b, fine = (doubt.run(forcing, rain=rain, **x) for x in (
        dict(mixing=0), dict(mixing=10), dict(mixing=0, cells=2)))  # fmt: skip
    causes = {c.name: c.moved for c in answer.causes}
    assert causes["mixing"] == pytest.approx(wam.misplaced(a, b))
    assert causes["cells"] == pytest.approx(2 * wam.misplaced(a, fine))
