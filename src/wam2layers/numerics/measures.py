"""The same few measures for every experiment, chosen because users report them."""

from pathlib import Path

import numpy as np

from wam2layers.numerics.case import RADIUS, Case


def land_mask(case: Case):
    """Land (Natural Earth 1:50m, public domain) for the Eiffel domain, on any grid inside it."""
    with np.load(Path(__file__).parent / "land_eiffel.npz") as f:
        lat, lon = f["lat"], f["lon"]
        land = np.unpackbits(f["land"])[: lat.size * lon.size].reshape(lat.size, lon.size)
    if case.lat.max() > 60.2 or case.lat.min() < 29.8 or case.lon.min() < -50.2 or case.lon.max() > 30.2:
        return None  # fmt: skip
    row = np.abs(lat[:, None] - case.lat).argmin(axis=0)
    col = np.abs(lon[:, None] - case.lon).argmin(axis=0)
    return land[np.ix_(row, col)].astype(bool)


def distance_to_rain(case: Case, tagged):
    """Distance [km] of every cell to the centre of the tagged water."""
    lat, lon = np.radians(case.lat)[:, None], np.radians(case.lon)
    xyz = np.stack(np.broadcast_arrays(np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
    centre = (xyz * tagged * case.area[:, None]).sum(axis=(1, 2))
    centre /= np.linalg.norm(centre)
    return RADIUS / 1e3 * np.arccos(np.clip(np.tensordot(centre, xyz, axes=1), -1, 1))


def summary(case: Case, result):
    """Part of the tagged water [%] with a source, a source on land, etc., and its distance [km]."""
    area = case.area[:, None]
    total = (result["tagged"] * area).sum()
    percent = lambda x: float(100 * (x * area).sum() / total)
    land = land_mask(case)
    track = result["track"]
    row = {
        "found": percent(track),
        "land": percent(track * land) if land is not None else np.nan,
        "distance": float(
            (track * area * distance_to_rain(case, result["tagged"])).sum() / (track * area).sum()
        ),
        "edge": percent(result["edge"]),
        "left": percent(result["m"].sum(axis=0)),
    }
    if "clipped" in result:
        row["clipped"] = percent(result["clipped"] - result["gains"])
    else:
        row["residual"] = percent(result["residual"])
    return row


def misplaced(case: Case, a, b, block=1):
    """Part of the source [%] that has to move to turn pattern a into pattern b.

    Only the pattern counts: both are first divided by their total. block: compare sums over
    block x block cells, to ignore differences on small scales.
    """
    fields = []
    for x in (a, b):
        x = x * case.area[:, None]
        ny, nx = (size // block * block for size in x.shape)
        x = x[:ny, :nx].reshape(ny // block, block, nx // block, block).sum(axis=(1, 3))
        fields.append(x / x.sum())
    return float(50 * abs(fields[0] - fields[1]).sum())
