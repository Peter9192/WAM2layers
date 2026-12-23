"""The better scheme: order, bounds, conservation, and the same answer forward and backward."""

import numpy as np
import pytest

from helpers import rhine
from wam2layers.numerics import exact
from wam2layers.numerics.scheme import _face_value, track, vertical_flux


def orders(make, spacings, **settings):
    errors = []
    for d in spacings:
        case, m0, right = make(d=d, timestep=2400.0 * d)
        answer = track(case, m0=m0, **settings)["m"] / case.s[0]
        errors.append(exact.error(answer, right, case))
    return np.log2(np.array(errors[:-1]) / errors[1:]), errors


@pytest.mark.parametrize("backward", [True, False])
def test_shear_and_exchange(backward):
    """Two layers with different wind, vertical flux, rain and evaporation: exact in time and x."""
    make = lambda **k: exact.sheared_column(backward=backward, **k)
    order, errors = orders(make, (1.0, 0.5, 0.25))
    assert order.min() > 2.4 and errors[-1] < 2e-4
    order, errors = orders(make, (1.0, 0.5, 0.25), order=1)
    assert 0.85 < order.min() and order.max() < 1.05


def test_wind_at_all_angles():
    order, errors = orders(exact.tilted_rotation, (2.0, 1.0, 0.5))
    assert order.min() > 2.0 and errors[-1] < 2e-3


def test_time_step_of_the_vertical_exchange():
    """No wind: only exchange, evaporation and rain, for which second order is expected."""
    errors = []
    for dt in (6 * 3600.0, 3 * 3600.0, 1.5 * 3600.0):
        case, m0, right = exact.sheared_column(d=2.0, speeds=(0.0, 0.0), timestep=dt, rain=40.0)
        answer = track(case, m0=m0)["m"] / case.s[0]
        errors.append(exact.error(answer, right, case))
    order = np.log2(np.array(errors[:-1]) / errors[1:])
    assert order.min() > 1.9 and order.max() < 2.2


def everywhere_tagged(case):
    case = case.but(tag=np.ones_like(case.tag), tag_start=-1.0, tag_end=1e9)
    first = case.end if case.backward else case.start
    return case, case.at("s", first)


@pytest.mark.parametrize("backward", [True, False])
def test_uniform_stays_uniform(backward):
    """If all water is tagged it stays tagged, on real data. What comes in from outside is not."""
    case = rhine().but(backward=backward)
    case = case.but(end=3600.0)
    case, m0 = everywhere_tagged(case)
    residual = "untagged" if backward else "surroundings"  # that don't change the fraction
    result = track(case, m0=m0, residual=residual)
    fraction = result["m"] / case.at("s", case.start if backward else case.end)
    middle = np.s_[:, 15:26, 15:26]
    assert abs(fraction[middle] - 1).max() < 1e-12
    assert fraction.min() < 0.9  # the edge did notice, so something moved


@pytest.mark.parametrize("backward", [True, False])
@pytest.mark.parametrize("residual", ["surroundings", "untagged", "unknown"])
@pytest.mark.parametrize("kvf", [0.0, 3.0])
def test_nothing_gets_lost_or_negative(backward, residual, kvf):
    case = rhine().but(backward=backward, tag_start=0.0, tag_end=18 * 3600.0)
    result = track(case, residual=residual, kvf=kvf, timestep=1800.0)
    area = case.area[:, None]
    total = {k: (result[k] * area).sum() for k in ("track", "tagged", "edge", "residual", "m")}
    assert total["track"] + total["edge"] + total["residual"] + total["m"] == pytest.approx(
        total["tagged"], rel=1e-12
    )
    assert total["track"] > 0
    assert result["m"].min() > -1e-15 * result["m"].max()
    if residual != ("surroundings" if backward else "untagged"):
        end = case.at("s", case.start if backward else case.end)
        assert (result["m"] / end).max() < 1 + 1e-12


def test_bounds_with_fast_exchange():
    """More water moves between the layers in one step than there is: still between 0 and 1."""
    case, m0, right = exact.sheared_column(
        d=2.0, speeds=(0.0, 0.0), rain=100.0, hours=36, timestep=12 * 3600.0, kvf=20.0
    )
    fraction = track(case, m0=m0, substeps=1)["m"] / case.s[0]
    assert fraction.min() >= 0 and fraction.max() <= 1
    # and the layers are mixed, like in the exact solution
    assert np.allclose(fraction[0, 1:-1], fraction[1, 1:-1], rtol=0.2)


def test_limiter():
    """Water that leaves through both sides at once: what is left has no new extremes."""
    rng = np.random.default_rng(4)
    for _ in range(2000):
        west, here, east = rng.random(3) ** 3
        to_east, to_west = rng.dirichlet([1, 1, 1])[:2] * 0.95
        left = here - to_east * _face_value(west, here, east, to_east, 3)
        left -= to_west * _face_value(east, here, west, to_west, 3)
        left /= 1 - to_east - to_west
        assert min(west, here, east) - 1e-12 < left < max(west, here, east) + 1e-12


@pytest.mark.parametrize("backward", [True, False])
def test_one_dry_cell_does_not_decide_the_time_step(backward):
    case = rhine().but(backward=backward, end=3600.0, timestep=1200.0, tag_start=0.0)
    case = case.but(s=case.s.copy())
    case.s[:, 0, 20, 20] = 1e-4
    result = track(case, max_substeps=5)
    assert 5 <= result["substeps"] / 3 <= 6
    assert 0 < result["limited"] < 1e-3
    assert result["m"].min() >= -1e-15 and result["track"].sum() > 0


def test_bounds_in_wild_wind():
    """Random wind from cell to cell and strong rain: the fraction stays between 0 and 1."""
    rng = np.random.default_rng(1)
    lat, lon = exact.grid(0, 0, 20, 20, 1.0)
    shape = (2, 20, 20)
    s = rng.uniform(2, 20, shape)
    wind = rng.normal(0, 20, (2,) + shape)
    case = exact.steady_case(
        lat, lon, s, s * wind[0], s * wind[1], evap=1e-4, precip=rng.uniform(0, 1e-3, shape[1:]),
        hours=12, timestep=1800.0,
    )  # fmt: skip
    m0 = s * (rng.random(shape) > 0.5)
    fraction = track(case, m0=m0, residual="surroundings")["m"] / s
    assert fraction.min() > -1e-12 and fraction.max() < 1 + 1e-12


def boxes(case):
    a, b = np.zeros_like(case.tag), np.zeros_like(case.tag)
    b[14:26, 14:26] = 1
    a[16:28, 26:34] = 1  # just east of it, upwind
    return a, b


@pytest.mark.parametrize("residual", ["surroundings", "untagged", "unknown"])
def test_forward_and_backward_agree(residual):
    """Evaporation of A that rains in B: the same if we follow it from A or trace it from B.

    On a finer grid the two get closer. They would not with the choice of main, which is
    "surroundings" backward and "untagged" forward.
    """
    case = rhine().but(tag_start=0.0, tag_end=18 * 3600.0)
    a, b = boxes(case)
    area = case.area[:, None]

    def back_and_forth(back, forth, refine):
        settings = dict(timestep=600.0, refine=refine)
        x = track(case.but(tag=b, backward=True), residual=back, **settings)["track"] * a
        y = track(case.but(tag=a, backward=False), residual=forth, **settings)["track"] * b
        return (x * area).sum() / (y * area).sum() - 1

    coarse, fine = (abs(back_and_forth(residual, residual, n)) for n in (1, 3))
    assert fine < 0.003 and fine < coarse < 0.02
    if residual == "surroundings":
        assert back_and_forth("surroundings", "untagged", 3) > 0.02


def test_more_layers_give_the_same_when_layers_are_the_same():
    """Splitting a layer without shear and with full mixing changes nothing."""
    case = rhine()
    split = lambda x: np.stack([0.5 * x[:, 0], 0.5 * x[:, 0], 0.5 * x[:, 1], 0.5 * x[:, 1]], axis=1)
    four = case.but(s=split(case.s), fx=split(case.fx), fy=split(case.fy))
    two, four = track(case, kvf=1000.0), track(four, kvf=1000.0)
    assert four["track"].sum() == pytest.approx(two["track"].sum(), rel=0.02)


def test_vertical_flux_closes_the_balance():
    rng = np.random.default_rng(2)
    w0, w1 = rng.uniform(5, 10, (2, 3, 4, 4))
    u, v = rng.normal(size=(3, 4, 5)), rng.normal(size=(3, 5, 4))
    evap, rain = rng.random((4, 4)), rng.random((3, 4, 4))
    fz, r = vertical_flux(u, v, w0, w1, evap, rain)
    for k in range(3):
        change = -np.diff(u[k], axis=1) - np.diff(v[k], axis=0) - rain[k] + r[k]
        change += fz[k - 1] if k > 0 else 0
        change += -fz[k] if k < 2 else evap
        assert np.allclose(change, w1[k] - w0[k])
    share = (w0 + w1) / (w0 + w1).sum(axis=0)
    assert np.allclose(r, share * r.sum(axis=0))
