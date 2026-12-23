"""Does the input close the water balance, and on which scales does it not?"""

import numpy as np

from wam2layers.numerics.case import Case


def terms(case: Case, by_interval=True):
    """Hourly terms of the balance of the column [kg m-2 per hour], [time, lat, lon].

    residual = storage change + divergence - evaporation + precipitation.
    Without the outer ring, where the divergence isn't known.
    """
    area = case.area[:, None]
    n = len(case.s) - 1
    result = {}
    s = case.s.sum(axis=1, dtype="f8")
    result["storage"] = np.diff(s, axis=0)
    divergence = np.empty((n,) + s.shape[1:])
    for t in range(n):
        u, v = case.face_fluxes(
            *(0.5 * (f[t].sum(0, dtype="f8") + f[t + 1].sum(0, dtype="f8")) for f in (case.fx, case.fy))
        )  # fmt: skip
        divergence[t] = (np.diff(u, axis=1) + np.diff(v, axis=0)) / area * case.interval
    result["divergence"] = divergence
    for name in ("evap", "precip"):
        x = getattr(case, name).astype("f8")
        result[name] = (x[1:] if by_interval else 0.5 * (x[1:] + x[:-1])) * case.interval
    result["residual"] = (
        result["storage"] + result["divergence"] - result["evap"] + result["precip"]
    )
    return {name: x[:, 1:-1, 1:-1] for name, x in result.items()}


def block_mean(x, hours, cells):
    """Mean over blocks of hours x cells x cells."""
    nt, ny, nx = (size // block * block for size, block in zip(x.shape, (hours, cells, cells)))
    x = x[:nt, :ny, :nx]
    shape = (nt // hours, hours, ny // cells, cells, nx // cells, cells)
    return x.reshape(shape).mean(axis=(1, 3, 5))


def table(case: Case, blocks=((1, 1), (6, 1), (24, 1), (1, 8), (24, 8), (24, 40)), **kwargs):
    """Size (rms) of the residual and of E and P in mm/day, for averages over larger blocks."""
    t = terms(case, **kwargs)
    per_day = 86400 / case.interval
    rows = []
    for hours, cells in blocks:
        averaged = {name: per_day * block_mean(x, hours, cells) for name, x in t.items()}
        row = {name: np.sqrt((x**2).mean()) for name, x in averaged.items()}
        rows.append({"hours": hours, "cells": cells} | row | {"mean": averaged["residual"].mean()})
    return rows


def vertical_exchange(case: Case, step=1):
    """Per hour: size of the net vertical flux and of what doesn't close [mm/day], domain mean."""
    from wam2layers.numerics.scheme import vertical_flux

    rows = {"fv": [], "residual": [], "mean residual": []}
    area = case.area[:, None]
    for t in range(0, len(case.s) - 1, step):
        t0, t1 = t * case.interval, (t + 1) * case.interval
        th = 0.5 * (t0 + t1)
        w0, w1 = case.at("s", t0) * area, case.at("s", t1) * area
        u, v = case.face_fluxes(case.at("fx", th), case.at("fy", th))
        rain, evap = (x * case.interval * area for x in case.rain_and_evap(th, True))
        part = (w0 + w1) / (w0 + w1).sum(axis=0)
        fz, r = vertical_flux(
            u * case.interval, v * case.interval, w0, w1, evap, part * rain
        )
        per_day = 86400 / case.interval / area
        inner = np.s_[1:-1, 1:-1]
        rows["fv"].append(abs(fz[0] * per_day)[inner].mean())
        rows["residual"].append(abs(r.sum(axis=0) * per_day)[inner].mean())
        rows["mean residual"].append((r.sum(axis=0) * per_day)[inner].mean())
    return {k: np.array(x) for k, x in rows.items()}
