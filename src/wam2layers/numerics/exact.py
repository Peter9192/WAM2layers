"""Cases with a known answer.

Each function returns (case, m0, exact): the input, the tagged water at the start [kg m-2], and
the exact answer at the end as tagged fraction [layer, lat, lon].

"Exact" refers to the *equations* in docs/right_answer/equations.md, with fluxes that are exact at
the cell centres. The scheme of main also has its own exact answer: `donor_cell_answer`.
"""

import numpy as np
from scipy.linalg import expm
from scipy.stats import binom

from wam2layers.numerics.case import RADIUS, Case

HOUR = 3600.0


def steady_case(lat, lon, s, fx, fy, evap=0.0, precip=0.0, hours=48, **settings):
    """A case in which nothing changes in time. fx, fy, s broadcast to [layer, lat, lon]."""
    shape = (2, 2, len(lat), len(lon))
    full = lambda x, shape: np.array(np.broadcast_to(np.asarray(x, dtype=float), shape))
    settings = {"tag_start": 0.0, "tag_end": -1.0, "backward": False, "timestep": 600.0} | settings
    return Case(
        lat=lat,
        lon=lon,
        s=full(s, shape),
        fx=full(fx, shape),
        fy=full(fy, shape),
        evap=full(evap, shape[:1] + shape[2:]),
        precip=full(precip, shape[:1] + shape[2:]),
        tag=settings.pop("tag", np.zeros(shape[2:])),
        interval=hours * HOUR,
        start=0.0,
        end=hours * HOUR,
        **settings,
    )


def grid(west, south, east, north, d):
    """Cell centres of a grid with spacing d [degrees] that fills the box exactly."""
    lon = np.arange(west + d / 2, east, d)
    lat = np.arange(north - d / 2, south, -d)
    return lat, lon


def blob(lat, lon, lat0, lon0, width):
    """Smooth blob on the sphere, with a width in degrees. Any shape: lat [ny, 1], lon [nx]."""
    lat, lon, lat0, lon0 = map(np.radians, (lat, lon, lat0, lon0))
    cos = np.sin(lat) * np.sin(lat0) + np.cos(lat) * np.cos(lat0) * np.cos(lon - lon0)
    return np.exp((cos - 1) / np.radians(width) ** 2)


def zonal_wind(d=0.5, speed=10.0, hours=48, width=2.0, backward=False, **settings):
    """The atmosphere turns around the axis of the earth: a blob moves east without changing.

    speed: wind at the equator [m/s].
    """
    lat, lon = grid(-20, -4, 20, 4, d)
    phi = np.radians(lat)[:, None]
    case = steady_case(
        lat, lon, 10.0, 10.0 * speed * np.cos(phi), 0.0, hours=hours, backward=backward, **settings
    )
    distance = np.degrees(speed / RADIUS) * hours * HOUR * (-1 if backward else 1)
    start = np.exp(-0.5 * ((lon + distance / 2) / width) ** 2) * np.ones_like(phi)
    end = np.exp(-0.5 * ((lon - distance / 2) / width) ** 2) * np.ones_like(phi)
    return case, 10.0 * np.stack([start, start]), np.stack([end, end])


def tilted_rotation(d=1.0, tilt=60.0, hours=72, speed=15.0, width=5.0, **settings):
    """Solid-body rotation around a tilted axis (test 1 of Williamson et al., 1992).

    The blob moves over the sphere along a great circle, through grid lines at all angles.
    """
    lat, lon = grid(-60, -50, 60, 50, d)
    phi, lam, a = np.radians(lat)[:, None], np.radians(lon), np.radians(tilt)
    u = speed * (np.cos(phi) * np.cos(a) + np.sin(phi) * np.cos(lam) * np.sin(a))
    v = -speed * np.sin(lam) * np.sin(a) * np.ones_like(phi)
    case = steady_case(lat, lon, 10.0, 10.0 * u, 10.0 * v, hours=hours, **settings)
    axis = np.array([-np.sin(a), 0.0, np.cos(a)])  # axis of rotation
    angle = speed / RADIUS * hours * HOUR
    half = [rotate(np.array([1.0, 0.0, 0.0]), axis, s * angle / 2) for s in (-1, 1)]
    fields = [
        blob(lat[:, None], lon, np.degrees(np.arcsin(p[2])), np.degrees(np.arctan2(p[1], p[0])), width)
        for p in half
    ]  # fmt: skip
    return case, 10.0 * np.stack([fields[0]] * 2), np.stack([fields[1]] * 2)


def rotate(p, axis, angle):
    """Rodrigues' formula."""
    return (
        p * np.cos(angle)
        + np.cross(axis, p) * np.sin(angle)
        + axis * np.dot(axis, p) * (1 - np.cos(angle))
    )


def sheared_column(
    d=0.5, speeds=(15.0, 3.0), water=(8.0, 16.0), rain=20.0, hours=48, width=3.0, backward=False, **settings
):  # fmt: skip
    """Two layers with different wind, that exchange water; evaporation equals rain [mm/day].

    The vertical flux follows from the balance: the upper layer rains, and gets that water from
    below. For each wave number in longitude the equations are two linear ODEs, solved exactly.
    Tagged water is in the lower layer at the start.
    """
    lat, lon = grid(-60, -4, 60, 4, d)
    phi = np.radians(lat)[:, None]
    water = np.array(water)
    rain = rain / 86400
    s = water[:, None, None] * np.ones((2, len(lat), len(lon)))
    fx = s * np.array(speeds)[:, None, None] * np.cos(phi)
    case = steady_case(
        lat, lon, s, fx, 0.0, evap=rain, precip=rain, hours=hours, backward=backward, **settings
    )
    from_upper, from_lower = exchange(water, rain, case.kvf, backward)
    # d/dt rho = matrix . rho, with only what changes the fraction:
    # forward the evaporation dilutes the lower layer; backward the (untagged) rain dilutes both
    new = np.array([0, rain / water[1]]) if not backward else np.full(2, rain / water.sum())
    exchange_matrix = np.array(
        [[-from_lower - new[0], from_lower], [from_upper, -from_upper - new[1]]]
    )
    start = np.stack([0 * lon, np.exp(-0.5 * (lon / width) ** 2)])
    waves = 2 * np.pi * np.fft.fftfreq(len(lon), np.radians(d))
    sign = -1 if backward else 1
    omega = sign * np.array(speeds) / RADIUS
    hat = np.fft.fft(start, axis=1)
    for n, wave in enumerate(waves):
        hat[:, n] = expm(hours * HOUR * (exchange_matrix - 1j * wave * np.diag(omega))) @ hat[:, n]
    end = np.real(np.fft.ifft(hat, axis=1))
    everywhere = np.ones((1, len(lat), 1))
    return case, s * start[:, None, :] * everywhere, end[:, None, :] * everywhere


def exchange(water, rain, kvf, backward):
    """Rates [1/s] at which the fraction in the lower layer follows the upper, and vice versa."""
    upward = rain * water[0] / water.sum()  # net flux, replaces the rain from the upper layer
    if backward:
        return (1 + kvf) * upward / water[1], kvf * upward / water[0]
    return kvf * upward / water[1], (1 + kvf) * upward / water[0]


def donor_cell_answer(steps, courant):
    """What the *scheme* of main should give for one full cell in a constant wind.

    In every step a part `courant` of the water moves one cell on, so the distance is a binomial
    distribution. A difference with this is a mistake in the code, not in the scheme.
    """
    return binom.pmf(np.arange(steps + 1), steps, courant)


def error(answer, exact, case):
    """Error in the tagged water, relative to the total amount (L1 norm).

    Without the outer ring of cells: that is outside the domain, for all models.
    """
    weight = case.s[0] * case.area[:, None]
    weight[:, [0, -1]] = weight[:, :, [0, -1]] = 0
    return float((abs(answer - exact) * weight).sum() / (abs(exact) * weight).sum())
