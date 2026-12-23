"""Where did the rain of July 2021 in the Eifel come from? Two methods, and several assumptions.

    python scripts/two_methods.py FOLDER_WITH_RAW_ERA5 OUT [--most 1]

FOLDER has the ERA5 files of the Eiffel example and its region-eiffel.nc. Each run is kept in OUT, so
it can stop and go on: `--most 1` does one run at a time. In all it takes about half an hour, and
4 GB on disk. At the end it draws OUT/two_methods.png and writes OUT/two_methods.md.
"""

import argparse
import time
import warnings
from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr

import wam2layers as wam
from wam2layers.wings import parcels

NUMBER = 300_000
START, STOP, RAIN_FROM = "2021-07-01T00", "2021-07-15T00", "2021-07-13T00"
MIXED = [(2, 3), (2, "air"), (8, 3), (8, "air"), (2, 0), (2, 10), (8, 0), (1, 0)]
# Eight layers in cells need 9 GB: the core keeps all steps of an hour, and thin layers need many
RUNS = {"cells/2 2 3": ("cells/2", 2, 3)}  # each cell cut in 2 x 2
RUNS |= {  # name: (method, layers, mixing), the most telling ones first
    f"{method} {layers} {mixing}": (method, layers, mixing)
    for layers, mixing in MIXED
    for method in ("cells", "parcels")
    if method == "parcels" or (mixing != "air" and layers < 8)
}


class Finer(wam.Flow):
    """The same weather in cells that are cut in `cut` x `cut`, so that only the smearing changes.

    Water is divided evenly, and the wind changes linearly between the sides of the old cell, as
    it does for a parcel.
    """

    def __init__(self, forcing, cut=2, **settings):
        self.whole, self.cut = wam.Flow(forcing, **settings), cut
        super().__init__(finer(forcing, cut), **settings)

    def _at(self, i):
        water, east, south = self.whole._at(i)
        cut = self.cut
        water = water / self.whole.area
        for axis in (1, 2):
            water = np.repeat(water, cut, axis)
        east = np.repeat(between_sides(east, cut, 2), cut, 1) / cut
        south = np.repeat(between_sides(south, cut, 1), cut, 2) / cut
        return water * self.area, east, south


def finer(field, cut):
    """The same values on the finer grid."""
    where, new = {}, {}
    for name in ("latitude", "longitude"):
        middle = field[name].values.astype(float)
        step = (middle[-1] - middle[0]) / (len(middle) - 1)
        inside = (np.arange(cut) + 0.5) / cut - 0.5
        where[name] = np.repeat(np.arange(len(middle)), cut)
        new[name] = (middle[:, None] + step * inside).ravel()
    return field.isel(where).assign_coords(new)


def between_sides(flux, cut, axis):
    flux = np.moveaxis(flux, axis, -1)
    place = np.arange((flux.shape[-1] - 1) * cut + 1) / cut
    side = np.minimum(place.astype(int), flux.shape[-1] - 2)
    part = place - side
    return np.moveaxis(
        flux[..., side] * (1 - part) + flux[..., side + 1] * part, -1, axis
    )


def make_layers(raw, layers, file):
    """Raw ERA5 to layers, day by day, in one file. With the air, for `mixing="air"`."""
    days = np.arange(START[:10], "2021-07-16", dtype="datetime64[D]")
    part = file.with_suffix(".part")
    part.unlink(missing_ok=True)
    for k, day in enumerate(days):
        atmosphere = wam.open_atmosphere(
            sorted(raw.glob(f"ERA5_{day}_*.nc")), wam.recipes.era5
        )
        data = parcels.layered(atmosphere, layers).drop_vars("ps", errors="ignore")
        data["time"].encoding.update(units=f"hours since {days[0]}", dtype="float64")
        if k == 0:
            data.to_netcdf(part, unlimited_dims="time")
            continue
        hours = (data.time.values - np.datetime64(days[0])) / np.timedelta64(1, "h")
        with netCDF4.Dataset(part, "a") as old:
            n = len(old["time"])
            old["time"][n:] = hours
            for name in data.data_vars:
                old[name][n : n + len(hours)] = data[name].values
    part.rename(file)


def run(name, raw, out):
    method, layers, mixing = RUNS[name]
    file = out / f"layers_{layers}.nc"
    if not file.exists():
        make_layers(raw, layers, file)
        print("made", file, flush=True)
    data = xr.open_dataset(file).sel(time=slice(START, STOP))
    tag = wam.region(raw / "region-eiffel.nc", data) * wam.during(data, RAIN_FROM)
    if method == "parcels":
        return parcels.track(data, rain=tag, number=NUMBER, mixing=mixing)
    data = data[["water", "east", "north", "rain", "evaporation"]].load()
    if method == "cells":
        return wam.track(data, rain=tag, mixing=mixing)
    cut = int(method.split("/")[1])
    output = Finer(data, cut, mixing=mixing).track(rain=finer(tag, cut))
    return coarser(output, data, cut)


def coarser(output, data, cut):
    """The output of the finer grid on the grid of `data`, with the same water."""
    kg = output.drop_vars("area") * output.area
    for name in ("latitude", "longitude"):
        kg = kg.assign_coords({name: np.arange(kg.sizes[name]) // cut})
        kg = kg.groupby(name).sum().assign_coords({name: data[name].values})
    kg = kg.transpose(..., "latitude", "longitude")
    area = kg.tagged.copy(
        data=wam.Flow(data).area * np.ones((1, kg.sizes["longitude"]))
    )
    return (kg / area).assign_coords(area=area).assign_attrs(output.attrs)


def compare(out):
    """The table and the figure, from the runs that are there."""
    runs = {}
    for name in RUNS:
        file = out / f"{name.replace('/', '_')}.nc"
        if file.exists():
            runs[name] = xr.open_dataset(file).load()
    lines = [
        "| run (layers, mixing) | found | edge | in air | unexplained | km away | misplaced next to parcels 2 3 | by chance |",
        "|---|---|---|---|---|---|---|---|",
    ]
    first = runs["parcels 2 3"]
    away = distance(first)
    for name, output in runs.items():
        kg = wam.budget(output)
        shares = [
            f"{float(kg[n] / kg.tagged):.1%}"
            for n in ("found", "edge", "in_air", "unexplained")
        ]
        km = float((output.found * output.area * away).sum() / kg.found)
        chance = np.hypot(output.attrs.get("sampling_error", 0), first.sampling_error)
        other = (
            ""
            if output is first
            else f"{wam.misplaced(output, first):.1%} | {chance:.1%}"
        )
        lines.append(
            "| " + " | ".join([name, *shares, f"{km:.0f}", other or " | "]) + " |"
        )
    pairs = [("cells 2 3", "cells/2 2 3")]
    for layers, mixing in [(2, 3), (2, 0), (2, 10), (1, 0)]:
        pairs.append((f"cells {layers} {mixing}", f"parcels {layers} {mixing}"))
    for mixing in (0, 10):
        for method in ("cells", "parcels"):
            pairs.append((f"{method} 2 3", f"{method} 2 {mixing}"))
    pairs += [
        (f"{m} 2 3", f"{m} {other}")
        for other in ("1 0", "8 3")
        for m in ("cells", "parcels")
    ]
    pairs += [
        ("parcels 8 air", f"parcels {run}") for run in ("8 0", "8 3", "2 0", "2 air")
    ]
    pairs += [("parcels 2 air", f"parcels {run}") for run in ("2 0", "2 3", "2 10")]
    lines += ["", "| misplaced between | | | by chance |", "|---|---|---|---|"]
    for a, b in pairs:
        if a in runs and b in runs and a != b:
            chance = np.hypot(*(runs[n].attrs.get("sampling_error", 0) for n in (a, b)))
            lines.append(
                f"| {a} | {b} | {wam.misplaced(runs[a], runs[b]):.1%} | {chance:.1%} |"
            )
    if "cells/2 2 3" in runs:
        coarse, fine = (
            runs[n].found * first.area.values for n in ("cells 2 3", "cells/2 2 3")
        )
        limit = wam.misplaced(
            (2 * fine - coarse).values, (first.found * first.area).values
        )
        lines += [
            "",
            f"Cells made ever smaller (extrapolated) next to parcels: {limit:.1%}",
        ]
    layers = xr.open_dataset(out / "layers_2.nc").isel(time=slice(0, 337))
    ratio = parcels.mixing_by_air(layers, 2, skip=7)[0]
    lines += [
        "",
        f"The vertical wind explains a `mixing` of {ratio:.2f} between the two layers, not 3.",
    ]
    text = "\n".join(lines) + "\n"
    (out / "two_methods.md").write_text(text)
    return runs, text


def distance(output):
    """Kilometres to where the tagged rain fell."""
    kg = output.tagged * output.area
    lat0, lon0 = (
        np.radians(float((kg * output[n]).sum() / kg.sum()))
        for n in ("latitude", "longitude")
    )
    lat, lon = np.radians(output.latitude), np.radians(output.longitude)
    cosine = np.sin(lat) * np.sin(lat0) + np.cos(lat) * np.cos(lat0) * np.cos(
        lon - lon0
    )
    return 6371 * np.arccos(cosine.clip(-1, 1))


def draw(runs, file):
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    mine = runs["parcels 2 3"]
    figure, axes = plt.subplots(2, 3, figsize=(17, 8), layout="constrained")
    titles = [
        "Cells (the core): two layers, mixing 3",
        "Parcels: the same assumptions",
        "Parcels: eight layers, mixed only by\nthe vertical wind (no guess for the mixing)",
    ]
    top = float(mine.found.quantile(0.998))
    for ax, name, title in zip(
        axes[0], ("cells 2 3", "parcels 2 3", "parcels 8 air"), titles
    ):
        if name in runs:
            image = runs[name].found.plot(
                ax=ax, vmin=0, vmax=top, cmap="YlGnBu", add_colorbar=False
            )
            mark(ax, runs[name], title)
    figure.colorbar(
        image,
        ax=axes[0],
        label="mm that evaporated here and\nrained on the Eifel",
        shrink=0.8,
    )
    kg = {n: r.found * r.area for n, r in runs.items()}
    share = {n: a / float(a.sum()) * 1e4 for n, a in kg.items()}
    pairs = [
        ("cells 2 3", "Smearing: cells minus parcels"),
        ("parcels 8 air", "Physics: eight layers with air minus two layers"),
    ]
    most = max(
        float(abs(share[n] - share["parcels 2 3"]).quantile(0.995))
        for n, _ in pairs
        if n in runs
    )
    for ax, (name, title) in zip(axes[1], pairs):
        if name in runs:
            gap = share[name] - share["parcels 2 3"]
            image = gap.plot(
                ax=ax, vmin=-most, vmax=most, cmap="RdBu_r", add_colorbar=False
            )
            mark(
                ax,
                runs[name],
                f"{title}\n{wam.misplaced(runs[name], mine):.1%} lies elsewhere",
            )
    figure.colorbar(
        image,
        ax=axes[1, :2],
        label="part of the found water, per cell (1 = 0.01%)",
        shrink=0.8,
    )
    names = ["found", "edge", "in_air", "unexplained"]
    left = np.zeros(len(runs))
    for name, colour in zip(names, ["#2a7f9e", "#9ec9d6", "#d9d9d9", "#e08a3c"]):
        part = [
            float(wam.budget(r)[name] / wam.budget(r).tagged) for r in runs.values()
        ]
        axes[1, 2].barh(
            [in_words(n) for n in runs],
            part,
            left=left,
            color=colour,
            label=name.replace("_", " "),
        )
        left += part
    axes[1, 2].invert_yaxis()
    axes[1, 2].legend(
        ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.12), frameon=False
    )
    axes[1, 2].set_xlabel("part of the tagged rain")
    figure.savefig(file, dpi=110)


def in_words(name):
    method, layers, mixing = RUNS[name]
    words = "vertical wind" if mixing == "air" else f"mixing {mixing}"
    return f"{method}, {layers} layer{'s' if layers > 1 else ''}, {words}"


def mark(ax, output, title):
    rain = output.tagged
    ax.contour(
        rain.longitude,
        rain.latitude,
        rain > 0,
        levels=[0.5],
        colors="crimson",
        linewidths=1,
    )
    ax.set(title=title, xlabel="", ylabel="", aspect=1.6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--most", type=int, default=len(RUNS))
    given = parser.parse_args()
    given.out.mkdir(exist_ok=True)
    warnings.filterwarnings("ignore", message=".*unexplained")
    todo = [n for n in RUNS if not (given.out / f"{n.replace('/', '_')}.nc").exists()]
    for name in todo[: given.most]:
        begin = time.perf_counter()
        output = run(name, given.raw, given.out)
        output.to_netcdf(given.out / f"{name.replace('/', '_')}.nc")
        kg = wam.budget(output)
        shares = {
            n: f"{float(kg[n] / kg.tagged):.2%}"
            for n in ("found", "edge", "in_air", "unexplained")
        }
        print(name, shares, f"{time.perf_counter() - begin:.0f} s", flush=True)
    if {"cells 2 3", "parcels 2 3"} <= {n for n in RUNS if n not in todo[given.most :]}:
        runs, text = compare(given.out)
        print(text)
        draw(runs, given.out / "two_methods.png")
