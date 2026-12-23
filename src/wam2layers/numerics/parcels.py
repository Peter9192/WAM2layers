"""An independent second opinion: track parcels instead of concentrations.

This module reads the same input (a Case), but shares no numerics with `scheme.py` or
`main_scheme.py`. Even the fluxes through the faces and the vertical flux are worked out again.

A parcel moves with the wind F/S of its layer (or against it, backward), jumps to the other layer
now and then, and loses weight to evaporation (backward) or rain (forward). Within a cell the
fluxes change linearly from face to face, which gives an exact path (Pollock, 1988), and all rates
are constant, so jumps and losses are exact too. What remains is that all fields are kept constant
during a step of `timestep` seconds, and the sampling noise.
"""

import numpy as np
from numba import njit, prange

from wam2layers.numerics.case import RADIUS, Case


@njit(cache=True, inline="always")
def _time_to_face(x, low, high):
    """Time until a coordinate x in [0, 1] reaches a face, for a speed that is linear in x.

    low, high: speed at x=0 and at x=1 [cells per second].
    """
    speed = low + (high - low) * x
    if speed > 0:
        distance, at_face = 1.0 - x, high
    elif speed < 0:
        distance, at_face = -x, low
    else:
        return np.inf
    if at_face * speed <= 0:  # the speed drops to zero before the face
        return np.inf
    slope = high - low
    if abs(slope) < 1e-9 * abs(speed):
        return distance / speed
    return np.log(at_face / speed) / slope


@njit(cache=True, inline="always")
def _move(x, low, high, t):
    """Exact position after a time t."""
    slope = high - low
    speed = low + slope * x
    if abs(slope * t) < 1e-9:
        return x + speed * t
    return x + speed * np.expm1(slope * t) / slope


@njit(cache=True)
def _follow(j, i, k, y, x, weight, left, f, periodic, outside, rows):
    """Follow one parcel for `left` seconds. Books what it loses in the cells it visits."""
    u, v, water, jump, sink, extra = f
    ny, nx = u.shape[1], u.shape[2] - 1
    to_jump = np.random.exponential()  # in units of (rate x time): draw once, use up on the way
    while left > 0:
        w = water[k, j, i]  # flux / water: speed in cells per second
        west, east = u[k, j, i] / w, u[k, j, i + 1] / w
        north, south = v[k, j, i] / w, v[k, j + 1, i] / w
        tx = _time_to_face(x, west, east)
        ty = _time_to_face(y, north, south)
        tj = to_jump / jump[k, j, i] if jump[k, j, i] > 0 else np.inf
        t = min(left, tx, ty, tj)
        rate = sink[k, j, i] + extra[k, j, i]
        if rate != 0:
            lost = -weight * np.expm1(-rate * t)
            rows[0, j, i] += lost * sink[k, j, i] / rate
            rows[2, j, i] += lost * extra[k, j, i] / rate
            weight -= lost
        to_jump -= t * jump[k, j, i]
        x_speed = west + (east - west) * x
        y_speed = north + (south - north) * y
        if t == tx:
            y = min(max(_move(y, north, south, t), 0.0), 1.0)
            i, x = (i + 1, 0.0) if x_speed > 0 else (i - 1, 1.0)
            if periodic:
                i %= nx
        elif t == ty:
            x = min(max(_move(x, west, east, t), 0.0), 1.0)
            j, y = (j + 1, 0.0) if y_speed > 0 else (j - 1, 1.0)
        else:
            x = min(max(_move(x, west, east, t), 0.0), 1.0)
            y = min(max(_move(y, north, south, t), 0.0), 1.0)
            if t == tj:
                k = 1 - k
                to_jump = np.random.exponential()
        left -= t
        if outside[j, i]:
            rows[1, j, i] += weight
            return j, i, k, y, x, 0.0
    return j, i, k, y, x, weight


@njit(cache=True, parallel=True)
def _step(cell, pos, weight, seconds, f, periodic, outside, seed, booked):
    """Move all parcels. They are divided in batches, for parallel work and to estimate the noise."""
    batches = booked.shape[0]
    for b in prange(batches):
        np.random.seed(seed + b)
        for p in range(b, len(weight), batches):
            if weight[p] <= 0 or seconds[p] <= 0:
                continue
            j, i, k = cell[p]
            y, x = pos[p]
            j, i, k, y, x, w = _follow(
                j, i, k, y, x, weight[p], seconds[p], f, periodic, outside, booked[b]
            )
            cell[p, 0], cell[p, 1], cell[p, 2] = j, i, k
            pos[p, 0], pos[p, 1] = y, x
            weight[p] = w


def fields_for_parcels(case: Case, t0, t1, residual, rain_by_interval=True, kvf=None):
    """Fluxes [kg per second], water [kg] and rates [per second] for one step, in tracking direction."""
    kvf = case.kvf if kvf is None else kvf
    middle = 0.5 * (t0 + t1)
    s, fx, fy = (case.at(name, middle) for name in ("s", "fx", "fy"))
    rain, evap = case.rain_and_evap(middle, rain_by_interval)
    dlat, dlon = np.radians(abs(np.diff(case.lat[:2])))[0], np.radians(np.diff(case.lon[:2]))[0]
    phi = np.radians(case.lat)
    area = (RADIUS**2 * dlon * 2 * np.cos(phi) * np.sin(dlat / 2))[:, None]

    # Water through the faces [kg/s]. East is positive for u, south for v.
    ny, nx = s.shape[1:]
    u, v = np.zeros((2, ny, nx + 1)), np.zeros((2, ny + 1, nx))
    to_east = (fx + np.roll(fx, -1, axis=2)) / 2 * RADIUS * dlat  # through the east face
    u[:, :, 1:] = to_east
    u[:, :, 0] = to_east[:, :, -1]
    if not case.periodic:
        u[:, :, [0, -1]] = 0
    v[:, 1:-1] = -(fy[:, 1:] + fy[:, :-1]) / 2
    v[:, 1:-1] *= (RADIUS * dlon * np.cos((phi[1:] + phi[:-1]) / 2))[:, None]

    # Net flux from the upper to the lower layer, from the balance per m2
    ds = (case.at("s", t1) - case.at("s", t0)) / (t1 - t0)
    inflow = (u[:, :, :-1] - u[:, :, 1:] + v[:, :-1] - v[:, 1:]) / area
    share = s / (s[0] + s[1])
    total = ds[0] + ds[1] - inflow[0] - inflow[1] + rain - evap  # what does not close
    net = inflow[0] - share[0] * rain + share[0] * total - ds[0]

    down = np.maximum(net, 0) + kvf * np.abs(net)
    up = np.maximum(-net, 0) + kvf * np.abs(net)
    water = s * area
    jump, sink = np.zeros_like(s), np.zeros_like(s)
    if case.backward:
        # Water in the lower layer came from above with the downward flux
        u, v, total = -u, -v, -total
        jump[0], jump[1] = up / s[0], down / s[1]
        sink[1] = evap / s[1]
    else:
        jump[0], jump[1] = down / s[0], up / s[1]
        sink[:] = rain / (s[0] + s[1])
    gone = -total / (s[0] + s[1])  # rate at which unexplained water leaves (> 0) or enters
    if residual == "surroundings":  # it has the composition of the water around it
        extra = 0 * gone if case.backward else gone
    elif residual == "untagged":  # the tagged amount doesn't notice
        extra = gone if case.backward else 0 * gone
    elif residual == "unknown":
        extra = np.maximum(gone, 0)
    extra = np.stack([extra, extra])
    return u, v, water, jump, sink, extra


def track_parcels(
    case: Case,
    number=200_000,
    timestep=None,
    residual="surroundings",
    rain_by_interval=True,
    kvf=None,
    seed=1,
    batches=20,
    release=None,
    return_parcels=False,
):
    """Track parcels. Returns the same fields as `scheme.track` [kg m-2], and `batches` of `track`.

    number: how many parcels are released during the whole tagging period, all with the same
    amount of tagged water.
    release: (cell [n, 3], position [n, 2], weight [n]) to start with instead, for tests.
    """
    dt = timestep or case.timestep
    ny, nx = case.tag.shape
    outside = np.zeros((ny, nx), dtype=bool)
    outside[[0, -1]] = True
    if not case.periodic:
        outside[:, [0, -1]] = True
    area = case.area[:, None]
    booked = np.zeros((batches, 3, ny, nx))
    tagged = np.zeros((ny, nx))
    rng = np.random.default_rng(seed)

    if release is None:
        # How much tagged water in each step, to divide the parcels
        sources = [_tagged_source(case, t0, t1, rain_by_interval) for t0, t1 in case.steps(dt)]
        total = sum(s.sum() for s in sources if s is not None)
        per_parcel = total / number
        cell, pos = np.zeros((number, 3), dtype=np.int64), rng.random((number, 2))
        weight = np.zeros(number)
        offset, done, released = rng.random(), 0.0, 0
    else:
        sources = None
        cell, pos, weight = (np.array(x) for x in release)
        released = len(weight)

    for step, (t0, t1) in enumerate(case.steps(dt)):
        u, v, water, jump, sink, extra = fields_for_parcels(
            case, t0, t1, residual, rain_by_interval, kvf
        )
        seconds = np.full(len(weight), dt)
        if sources is not None and sources[step] is not None:
            source = sources[step]
            tagged += source
            cumulative = np.cumsum(source.ravel())
            first = released
            last = min(int(np.floor((done + cumulative[-1]) / per_parcel - offset)) + 1, number)
            amounts = (np.arange(first, last) + offset) * per_parcel - done
            index = np.minimum(np.searchsorted(cumulative, amounts, "right"), ny * nx - 1)
            new = slice(first, last)
            cell[new, 0], cell[new, 1] = np.unravel_index(index, (ny, nx))
            if case.backward:  # from the layers in proportion to their water
                share = case.at("s", 0.5 * (t0 + t1))
                share = (share[0] / share.sum(axis=0)).ravel()[index]
                cell[new, 2] = rng.random(last - first) > share
            else:
                cell[new, 2] = 1
            weight[new] = per_parcel
            seconds[new] = rng.random(last - first) * dt
            done += cumulative[-1]
            released = last
        fields = (u, v, water, jump, sink, extra)
        step_seed = seed * 1_000_003 + step * batches
        _step(cell, pos, weight, seconds, fields, case.periodic, outside, step_seed, booked)

    m = np.zeros((2, ny, nx))
    np.add.at(m, (cell[:, 2], cell[:, 0], cell[:, 1]), weight)
    result = {
        "track": booked[:, 0].sum(axis=0) / area,
        "edge": booked[:, 1].sum(axis=0) / area,
        "residual": booked[:, 2].sum(axis=0) / area,
        "tagged": tagged / area,
        "m": m / area,
        "batches": booked[:, 0] / area,
    }
    if return_parcels:
        result["parcels"] = (cell, pos, weight)
    return result


def _tagged_source(case, t0, t1, rain_by_interval):
    """Tagged water in one step [kg per cell], or None."""
    if not case.is_tagged(t0, t1):
        return None
    rain, evap = case.rain_and_evap(0.5 * (t0 + t1), rain_by_interval)
    source = (rain if case.backward else evap) * case.tag * case.area[:, None] * (t1 - t0)
    source[[0, -1]] = 0
    if not case.periodic:
        source[:, [0, -1]] = 0
    return source
