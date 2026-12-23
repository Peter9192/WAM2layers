"""The parcel model on its own: a known path, a well-mixed state, noise, and an exact solution."""

import numpy as np
import pytest

from helpers import rhine
from test_scheme import boxes, everywhere_tagged
from wam2layers.numerics import exact
from wam2layers.numerics.parcels import track_parcels


def put(case, lat, lon, layer, weight=None):
    """Parcels at given positions, as input for track_parcels."""
    south, west = np.sin(np.radians(case.lat - np.abs(np.diff(case.lat[:2])) / 2)), case.lon - np.diff(case.lon[:2]) / 2
    j = np.searchsorted(-south, -np.sin(np.radians(lat)))
    i = np.searchsorted(west, lon, side="right") - 1
    north = np.append(np.sin(np.radians(case.lat + np.abs(np.diff(case.lat[:2])) / 2)), 0)[j]
    y = (north - np.sin(np.radians(lat))) / (north - south[j])
    x = (lon - west[i]) / np.diff(case.lon[:2])
    weight = np.ones(len(lon)) if weight is None else weight
    return np.stack([j, i, layer], axis=1).astype(np.int64), np.stack([y, x], axis=1), weight


def where(case, cell, pos):
    half = np.abs(np.diff(case.lat[:2])) / 2
    north, south = (np.sin(np.radians(case.lat + s * half))[cell[:, 0]] for s in (1, -1))
    lat = np.degrees(np.arcsin(north - pos[:, 0] * (north - south)))
    return lat, case.lon[cell[:, 1]] + (pos[:, 1] - 0.5) * np.diff(case.lon[:2])


def test_known_path():
    """Solid-body rotation around a tilted axis: a great circle.

    The error decreases with the grid spacing: the path is exact for fluxes that are linear
    within a cell, but these are not exactly the wind."""
    tilt, speed, hours = 60.0, 15.0, 72
    axis = np.array([-np.sin(np.radians(tilt)), 0, np.cos(np.radians(tilt))])
    angle = speed / 6.371e6 * hours * 3600
    a, b = (exact.rotate(np.array([1.0, 0, 0]), axis, s * angle / 2) for s in (-1, 1))
    degrees = lambda p: (np.degrees(np.arcsin(p[2])), np.degrees(np.arctan2(p[1], p[0])))
    miss = []
    for d in (2.0, 1.0, 0.5):
        case, _, _ = exact.tilted_rotation(d=d, tilt=tilt, speed=speed, hours=hours, timestep=3600.0)
        start = put(case, *(np.array([x]) for x in degrees(a)), np.array([0]))
        cell, pos, _ = track_parcels(case.but(kvf=0.0), release=start, return_parcels=True)["parcels"]
        lat, lon = where(case, cell, pos)
        right = degrees(b)
        miss.append(np.hypot(lat[0] - right[0], (lon[0] - right[1]) * np.cos(np.radians(lat[0]))))
    assert miss[-1] < 0.04  # degrees, after a journey of 35 degrees
    assert miss[0] > 2 * miss[1] > 4 * miss[2]


@pytest.mark.parametrize("backward", [True, False])
def test_well_mixed_stays_well_mixed(backward):
    """Parcels everywhere in proportion to the water, on real data: they stay so.

    Sources, sinks and the residual renew the water, so the density of *tagged* water must follow
    the uniform solution: with everything tagged the fraction stays 1. Compare with the noise.
    """
    case = rhine().but(backward=backward, end=6 * 3600.0, timestep=600.0)
    case, m0 = everywhere_tagged(case)
    number = 400_000
    mass = (m0 * case.area[:, None]).ravel()
    rng = np.random.default_rng(3)
    index = rng.choice(mass.size, number, p=mass / mass.sum())
    k, j, i = np.unravel_index(index, m0.shape)
    start = np.stack([j, i, k], axis=1), rng.random((number, 2)), np.full(number, mass.sum() / number)
    residual = "untagged" if backward else "surroundings"  # that don't change the fraction
    old = track_parcels(case, release=start, residual=residual)["m"]
    new = track_parcels(case, number=100_000, seed=5, residual=residual)["m"]  # what is tagged on the way
    end = case.at("s", case.start if backward else case.end)
    fraction = (old + new) / end
    middle = np.s_[:, 16:25, 16:25]
    expected_noise = 1 / np.sqrt(number * (end * case.area[:, None]) / mass.sum())[middle]
    deviation = (fraction[middle] - 1) / expected_noise
    assert abs(deviation.mean()) < 4 / np.sqrt(deviation.size)
    assert 0.8 < deviation.std() < 1.2


def sheared(number, seed=1, timestep=3600.0, backward=False):
    """Sampled from the exact start: a normal distribution in longitude, uniform in latitude."""
    case, _, right = exact.sheared_column(d=0.5, backward=backward, timestep=timestep)
    rng = np.random.default_rng(seed)
    start = put(
        case, np.degrees(np.arcsin(rng.uniform(-0.03, 0.03, number))), rng.normal(0, 3.0, number), np.ones(number)
    )  # fmt: skip
    result = track_parcels(case, release=start, seed=seed)
    return case, result, right[:, 8] * np.array([8.0, 16.0])[:, None]


@pytest.mark.parametrize("backward", [True, False])
def test_sheared_column(backward):
    """Exact solution for wind shear, jumps and evaporation; the error is noise: N^-1/2."""
    errors = []
    for number in (4_000, 64_000, 1_024_000):
        case, result, right = sheared(number, backward=backward)
        profile = (result["m"] * case.area[:, None]).sum(axis=1)
        # tagged water at the start: 16 kg/m2 x integral of the normal distribution
        right = right / (16 * 3.0 * np.sqrt(2 * np.pi) / 0.5) * number
        errors.append(abs(profile - right).sum() / right.sum())
    rate = np.log(np.array(errors[:-1]) / errors[1:]) / np.log(16)
    assert errors[-1] < 0.01
    assert 0.4 < rate.mean() < 0.6


def test_time_step():
    """Paths and jumps are exact in steady flow: a longer step gives the same distribution."""
    long, short = (sheared(256_000, timestep=dt, seed=s)[1] for dt, s in ((24 * 3600.0, 1), (1200.0, 2)))
    a, b = (x["m"].sum(axis=1) for x in (long, short))
    assert abs(a - b).sum() / a.sum() < 0.03


@pytest.mark.parametrize("residual", ["surroundings", "untagged", "unknown"])
def test_nothing_gets_lost(residual):
    case = rhine()
    result = track_parcels(case, number=20_000, residual=residual)
    area = case.area[:, None]
    total = {k: (result[k] * area).sum() for k in ("track", "tagged", "edge", "residual", "m")}
    parts = total["track"] + total["edge"] + total["residual"] + total["m"]
    assert parts == pytest.approx(total["tagged"], rel=1e-9)


def test_forward_and_backward_agree():
    case = rhine().but(tag_start=0.0, tag_end=18 * 3600.0)
    a, b = boxes(case)
    area = case.area[:, None]
    back = track_parcels(case.but(tag=b, backward=True), number=400_000)["batches"]
    forth = track_parcels(case.but(tag=a, backward=False), number=400_000)["batches"]
    back, forth = ((x * box * area).sum(axis=(1, 2)) for x, box in ((back, a), (forth, b)))
    noise = np.sqrt(len(back)) * np.hypot(back.std(), forth.std())
    assert abs(back.sum() - forth.sum()) < max(4 * noise, 0.01 * back.sum())
