"""What `wam2layers.tracking` does in cases with a known answer."""

import numpy as np
import pytest
import xarray as xr

from helpers import VERIFY, dataset, rhine, track_with_wam2layers
from wam2layers.numerics import exact
from wam2layers.numerics.case import load_case
from wam2layers.numerics.main_scheme import track_main
from wam2layers.tracking.core import calculate_fz


def test_copy_with_switches_is_the_same_as_main():
    """`main_scheme` (used for the error budget) against stored output of main."""
    with xr.open_dataset(f"{VERIFY}/backtrack_2022-08-31T18-00.nc") as ds:
        reference = ds.e_track.values.squeeze()
    # the other output of this reference (18:00-23:00) is not in the file
    whole = load_case("tests/test_data/config_rhine.yaml", ".", f"{VERIFY}/preprocessed_data")
    answer = track_main(whole.but(start=18 * 3600.0))["track"]
    assert abs(answer - reference).max() < 2e-5 * reference.max()


@pytest.mark.parametrize("backward", [True, False])
def test_copy_with_switches_is_the_same_as_main_now(backward):
    case = rhine().but(backward=backward, tag_start=0.0)
    ours, main = track_main(case), track_with_wam2layers(case)
    assert abs(ours["m"] - main["m"]).max() < 1e-6 * main["m"].max()


@pytest.mark.parametrize("backward", [True, False])
@pytest.mark.parametrize("courant", [0.5, 0.2])
def test_constant_wind_gives_the_exact_answer_of_the_donor_cell_scheme(courant, backward):
    """Code against scheme: a full cell spreads like a binomial distribution, to rounding."""
    speed = courant * 111194.93 * 0.5 / 600  # main works with degrees of 111089.56 m
    case, _, _ = exact.zonal_wind(d=0.5, speed=speed, hours=4, backward=backward)
    m0 = np.zeros(case.s.shape[1:])
    m0[:, :, 40] = 1.0
    answer = track_with_wam2layers(case, m0)["m"][1, 8]
    # courant number of the scheme on this latitude, with the lengths and area that main uses
    dy = 111089.56 * 0.5
    c = case.fx[0, 1, 8, 0] * dy * 600 / (10.0 * case.area[8])
    expected = exact.donor_cell_answer(24, min(c, 0.5))
    cells = np.arange(25) * (-1 if backward else 1) + 40
    assert abs(answer[cells] - expected).max() < 1e-12


def test_strong_wind_is_slowed_down():
    """Scheme against equations: above half a cell per step, the wind of main is too slow."""
    speed = 0.9 * 111194.93 * 0.5 / 600
    case, m0, right = exact.zonal_wind(d=0.5, speed=speed, hours=12, width=1.0)
    row = track_with_wam2layers(case, m0)["m"][1, 8]
    centre = lambda x: (x * case.lon).sum() / x.sum()
    moved, should = centre(row) - centre(m0[1, 8]), centre(right[1, 8]) - centre(m0[1, 8])
    assert moved / should == pytest.approx(0.5 / 0.9, abs=0.01)


def test_wind_at_all_angles():
    case, m0, right = exact.tilted_rotation(d=2.0, timestep=2400.0)
    answer = track_with_wam2layers(case, m0)["m"] / 10.0
    assert exact.error(answer, right, case) < 0.45  # a lot, but 2 if the blob isn't there


@pytest.mark.parametrize(
    "bug", [pytest.param(True, marks=pytest.mark.xfail(strict=True, raises=AssertionError)), False]
)
def test_two_layers_converge_to_the_equations(bug):
    """With E and P divided by the area, the error does not get smaller on a finer grid."""
    errors = []
    for d, dt in ((1.0, 2400.0), (0.5, 1200.0), (0.25, 600.0)):
        case, m0, right = exact.sheared_column(d=d, timestep=dt)
        answer = track_main(case, m0=m0, bug_area=bug)["m"] / case.s[0]
        errors.append(exact.error(answer, right, case))
    order = np.log2(errors[1] / errors[2])
    assert 0.8 < order < 1.1


def column(s0, s1, **fluxes):
    lat, lon = np.array([1.0, 0.0, -1.0]), np.array([0.0, 1.0, 2.0])
    case = exact.steady_case(lat, lon, 1.0, 0.0, 0.0)
    state = lambda s: dataset(case, s_upper=np.full((3, 3), s[0]), s_lower=np.full((3, 3), s[1]))
    names = ["fx_upper", "fx_lower", "fy_upper", "fy_lower", "evap", "precip"]
    F = dataset(case, **{name: np.full((3, 3), fluxes.get(name, 0.0)) for name in names})
    return F, state(s0), state(s1)


@pytest.mark.parametrize("kvf", [0.0, 3.0])
def test_vertical_flux_never_moves_more_than_there_is(kvf):
    """All water goes from the upper to the lower layer in one step: this has to be limited."""
    F, S0, S1 = column((10.0, 1.0), (1.0, 10.0))
    moved = calculate_fz(F, S0, S1, 600.0, kvf).values * 600
    assert (moved > 0).all()
    assert np.allclose(moved * (1 + kvf), 5.5)  # the gross flux empties the smallest layer


@pytest.mark.parametrize("backward", [True, False])
@pytest.mark.parametrize("full", [0, 1])
def test_excess_water_goes_to_the_other_layer(full, backward):
    """One layer is fully tagged and shrinks: tagged water must not get lost.

    The water goes away with the residual, so nothing takes the tagged water along.
    """
    lat, lon = exact.grid(0, 0, 5, 5, 1.0)
    case = exact.steady_case(
        lat, lon, 10.0, 0.0, 0.0, hours=1, timestep=3600.0, kvf=0.0, backward=backward
    )
    case.s[0 if backward else 1, full] = 9.0
    inner = np.s_[..., 1:-1, 1:-1]
    m0 = np.zeros((2, 5, 5))
    m0[full][inner] = 10.0
    result = track_with_wam2layers(case, m0)
    assert np.allclose(result["m"][full][inner], 9.0)
    assert np.allclose(result["m"][1 - full][inner], 1.0)
    assert np.allclose(result["losses"][inner], 0.0)
