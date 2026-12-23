"""Prototype glue: moves from the stored two-layer forcing, or from raw ERA5 on all its levels."""

import sys
from pathlib import Path

import numpy as np
import xarray as xr
from moves import make_moves

BASE = Path.home() / "wam2layers/council/base"
DATA = BASE / "tests/test_data"
sys.path.insert(0, str(BASE / "src"))
from wam2layers.model.grid import get_grid_info  # noqa: E402

G = 9.80665


def stored(day="2022-08-31"):
    ds = xr.open_dataset(DATA / f"verify_output/preprocessed_data/{day}_fluxes_storages.nc").load()
    pair = lambda n: np.stack([ds[f"{n}_lower"].values, ds[f"{n}_upper"].values], 1).astype(float)  # noqa: E731
    return dict(water=pair("s"), fx=pair("fx"), fy=pair("fy"), rain=ds.precip.values.astype(float),
                evaporation=ds.evap.values.astype(float), grid=ds[["latitude", "longitude"]])  # fmt: skip


def raw(edges):
    """ERA5 model levels to layers; edges are parts of the surface pressure, from 1 (ground) to 0."""
    from wam2layers.atmosphere.era5 import get_edges

    d = DATA / "era5"
    read = lambda n: xr.open_dataarray(d / f"ERA5_2022-08-31_{n}.nc")  # noqa: E731
    q, u, v, sp = (read(n).transpose("time", ...).values.astype(float) for n in ("ml_q", "ml_u", "ml_v", "sp"))
    a, b = get_edges(list(read("ml_q").level.values))
    p = a[:, None, None] + b[:, None, None] * sp[:, None]  # [time, level + 1, M, N]
    water = q * np.diff(p, axis=1) / G
    out = {"water": [], "fx": [], "fy": []}
    for low, high in zip(edges, edges[1:]):
        part = np.minimum(p[:, 1:], low * sp[:, None]) - np.maximum(p[:, :-1], high * sp[:, None])
        w = water * np.maximum(part, 0) / np.diff(p, axis=1)
        for name, wind in (("water", 1), ("fx", u), ("fy", v)):
            out[name].append((w * wind).sum(1))
    tp, e = read("tp").values.astype(float), read("e").values.astype(float)
    return {k: np.stack(x, 1) for k, x in out.items()} | dict(
        rain=(np.maximum(tp, 0) + np.maximum(e, 0)) / 3.6, evaporation=np.maximum(-e, 0) / 3.6,
        grid=read("sp")[["latitude", "longitude"]] if False else read("sp").to_dataset(name="sp"))  # fmt: skip


def finer(water, rain, evap, fx, fy, k):
    """Divide each cell in k x k, all in kg. This adds no information about the weather: it only smears less.

    Water, rain and evaporation are divided equally. Between two opposite sides the flux changes linearly, so
    each small cell also gets an equal part of what the large cell gains or loses.
    """
    split = lambda a: a.repeat(k, -1).repeat(k, -2) / k**2  # noqa: E731

    def sides(a):  # the last axis has the sides; [..., n + 1] -> [..., n * k + 1]
        x = np.arange(a.shape[-1] * k - k + 1) / k
        i = np.minimum(x.astype(int), a.shape[-1] - 2)
        return a[..., i] * (1 - x + i) + a[..., i + 1] * (x - i)

    fx = sides(fx).repeat(k, -2) / k
    fy = sides(fy.swapaxes(-1, -2)).swapaxes(-1, -2).repeat(k, -1) / k
    return split(water), split(rain), split(evap), fx, fy


def all_moves(w, mixing, step=600, rain_time="interval", cells=1):
    """The moves of a day. A side has the mean flux of the cells next to it. cells=2 divides each cell in 2 x 2."""
    area, dy, dx = get_grid_info(w["grid"])
    area = area[:, None]
    lat = w["grid"].latitude.values
    dlat = abs(lat[1] - lat[0])
    side = 111089.56 * abs(w["grid"].longitude.values[1] - w["grid"].longitude.values[0]) * np.cos(
        np.deg2rad(np.append(lat + dlat / 2, lat[-1] - dlat / 2))
    )  # length of the north sides, and the last south side
    fx = np.pad(w["fx"], [(0, 0)] * 3 + [(1, 1)], mode="edge") * dy
    fx = (fx[..., 1:] + fx[..., :-1]) / 2
    fy = np.pad(w["fy"], [(0, 0)] * 2 + [(1, 1), (0, 0)], mode="edge")
    fy = -(fy[..., 1:, :] + fy[..., :-1, :]) / 2 * side[:, None]
    water, rain, evap = w["water"] * area, w["rain"] * area, w["evaporation"] * area
    if cells > 1:
        water, rain, evap, fx, fy = finer(water, rain, evap, fx, fy, cells)
    n = round(3600 * w.get("hours", 1) / step)  # steps between two input times
    moves, held, moved = [], 0, 0
    mix = lambda a, i, x: a[i] * (1 - x) + a[i + 1] * x  # noqa: E731
    for i in range(len(water) - 1):
        for j in range(n):
            mid = (j + 0.5) / n
            at = (lambda a: a[i + 1]) if rain_time == "interval" else (lambda a: mix(a, i, mid))  # noqa: B023
            m, h = make_moves(mix(water, i, j / n), mix(water, i, (j + 1) / n), mix(fx, i, mid) * step,
                              mix(fy, i, mid) * step, at(rain) * step, at(evap) * step, mixing)  # fmt: skip
            moves.append(m)
            held += h
            moved += abs(m.east).sum() + abs(m.south).sum()
    return moves, area, held / moved
