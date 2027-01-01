"""Make the figures of the pages, from results.csv and the maps in data-stress/results.

uv run assumptions/figures.py           # all of them
uv run assumptions/figures.py boundary  # or one
"""

import sys

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from c_diffusion import turn_a_blob
from common import CASES, HERE, read_found
from table import compare

from wam2layers.utils.grid import get_cell_sizes

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
CREDIT = "ERA5 (Copernicus Climate Change Service)"
plt.rcParams |= {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": GREY,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.titlelocation": "left",
    "axes.titlesize": 11,
    "grid.color": "#e7e7e7",
    "xtick.color": GREY,
    "ytick.color": GREY,
    "lines.linewidth": 2,
    "lines.markersize": 7,
    "legend.frameon": False,
    "savefig.dpi": 110,
}
NAMES = {"eifel": "Eifel, 14 days", "eifel-short": "Eifel", "africa": "West Africa"}


def save(figure, name, credit=CREDIT):
    figure.text(0.005, 0.005, credit, ha="left", fontsize=7, color=GREY)
    figure.savefig(HERE / "figures" / f"{name}.png", bbox_inches="tight")
    plt.close(figure)


def boundary():
    """Elsewhere, and how much of the wind shear two layers keep, for each boundary."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), layout="tight")
    for case, color in [("eifel", BLUE), ("africa", ORANGE)]:
        table = compare(case, "boundary", "usual formula").filter(like=" ps", axis=0)
        shear = pd.read_csv(HERE / f"shear_{case}.csv", index_col=0).iloc[:10]
        x = [float(name.split()[0]) for name in table.index]
        order = np.argsort(x)
        x = np.array(x)[order]
        left.plot(x, table.elsewhere.iloc[order], "o-", color=color, label=NAMES[case])
        x, y = shear.index.astype(float), shear["explained (%)"]
        right.plot(x, y, "o-", color=color, label=NAMES[case])
    left.set_title("Sources or rain in another place (%)")
    right.set_title("Part of the wind differences that two layers keep (%)")
    for ax in [left, right]:
        ax.set(xlabel="pressure at the boundary / surface pressure", ylim=(0, None))
        ax.axvline(0.80, color=GREY, lw=1, ls=":")
    left.text(0.803, left.get_ylim()[1] * 0.93, "usual", color=GREY, fontsize=9)
    left.legend()
    save(figure, "boundary")


def mixing():
    """Elsewhere for each mixing factor: compared with the usual 3, and with all levels."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="tight", sharey=True)
    factors = ["0", "0.5", "1", "2", "3", "5", "10"]
    variants = [f"kvf {x}" for x in factors] + ["complete mixing"]
    for case, color in [("eifel-short", BLUE), ("africa", ORANGE)]:
        for ax, of, reference in [
            (axes[0], None, "kvf 3"),
            (axes[1], "layers", "all levels, kvf 0"),
        ]:
            table = compare(case, "mixing", reference, of).loc[variants]
            ax.plot(factors, table.elsewhere[:-1], "o-", color=color, label=NAMES[case])
            ax.plot(["complete"], table.elsewhere.iloc[-1], "o", color=color)
    axes[0].set_title("Compared with a mixing factor of 3 (%)")
    axes[1].set_title("Compared with a layer for each level (%)")
    for ax in axes:
        ax.set(xlabel="mixing factor (kvf)", ylim=(0, None))
    axes[0].legend()
    save(figure, "mixing")


def maps(panels, name, box, size):
    """Show the found water of several runs, each as a part of its own total."""
    figure, axes = plt.subplots(
        1,
        len(panels),
        figsize=size,
        layout="constrained",
        subplot_kw={"projection": ccrs.PlateCarree()},
    )
    for ax, (title, (case, experiment, variant)) in zip(
        axes.flat, panels.items(), strict=True
    ):
        found = read_found(case, experiment, variant).squeeze()
        density = found / (get_cell_sizes(found)[0] * np.ones(found.shape))
        density = 1e9 * 100 * density / float(found.sum())  # % per 1000 km2
        levels = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1]
        if case == "africa":
            levels = [0.05, 0.1, 0.2, 0.5, 1, 2, 5]
        image = ax.contourf(
            found.longitude,
            found.latitude,
            density,
            levels,
            cmap="Blues",
            extend="max",
            norm=plt.matplotlib.colors.BoundaryNorm(levels, 256, extend="max"),
        )
        ax.coastlines(lw=0.6, color=GREY)
        ax.set_extent(box, ccrs.PlateCarree())
        ax.set_title(title, fontsize=10)
    figure.colorbar(image, ax=axes, shrink=0.8, label="% of it per 1000 km²")
    save(figure, name)


def blob():
    """A blob after four days in a wind that turns around once."""
    fields = turn_a_blob()
    names = {
        "start": "Start, and the right answer",
        "upwind": "Usual scheme (upwind)",
        "mc": "Second-order scheme",
        "upwind, 4 x 4": "Upwind, cells in 4 x 4",
    }
    figure, axes = plt.subplots(1, 4, figsize=(11, 3.2), layout="constrained")
    for ax, (name, title) in zip(axes, names.items(), strict=True):
        x, field = fields[name]
        x = x * 27.8
        image = ax.pcolormesh(x, x, field, cmap="Blues", vmin=0, vmax=1)
        ax.contour(x, x, field, [field.max() / 2], colors=ORANGE, linewidths=1.5)
        ax.set(xlim=(-700, 700), ylim=(-700, 700), aspect="equal", xlabel="km")
        ax.set_title(f"{title}\nhighest: {field.max():.2f}", fontsize=10)
        ax.grid(visible=False)
    figure.colorbar(image, ax=axes, label="tagged part of the water")
    save(figure, "blob", credit="Simulated")


def bars(ax, table, variants, title):
    """Show elsewhere for both cases, next to each other."""
    for k, (case, color) in enumerate([("eifel-short", BLUE), ("africa", ORANGE)]):
        values = table[case].elsewhere.reindex(variants.values())
        y = np.arange(len(variants)) + 0.2 * (2 * k - 1)
        ax.barh(y, values, height=0.36, color=color, label=NAMES[case])
        for where, value in zip(y, values, strict=True):
            ax.text(value + 0.2, where, f"{value:.1f}", va="center", fontsize=8)
    ax.set_yticks(range(len(variants)), variants.keys(), color="#191919")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title(title)


def levels():
    """Elsewhere for fewer levels."""
    names = [
        "69 model levels",
        "22 model levels (usual)",
        "11 model levels",
        "6 model levels",
        "37 pressure levels",
        "13 pressure levels",
        "7 pressure levels",
    ]
    table = {
        case: compare(case, "levels", "137 model levels")
        for case in ["eifel-short", "africa"]
    }
    figure, ax = plt.subplots(figsize=(8, 4), layout="tight")
    title = "Sources or rain in another place, compared with all model levels (%)"
    bars(ax, table, {name: name for name in names}, title)
    ax.legend(loc="upper right")
    save(figure, "levels")


def layers():
    """Elsewhere for more layers, compared with all levels without extra mixing."""
    variants = {"2 layers, no mixing": "2 layers of equal water, kvf 0"}
    variants["2 layers, mixing factor 3 (usual)"] = "2 layers"
    for n in [3, 5, 10]:
        variants[f"{n} layers, no mixing"] = f"{n} layers of equal water, kvf 0"
        variants[f"{n} layers, mixing factor 3"] = f"{n} layers of equal water, kvf 3"
    variants["22 levels, no mixing"] = "22 levels, kvf 0"
    variants["All levels, mixing factor 3"] = "all levels, kvf 3"
    variants["All levels, boundary layer mixed"] = "all levels, mixed boundary layer"
    table = {
        case: compare(case, "layers", "all levels, kvf 0")
        for case in ["eifel-short", "africa"]
    }
    figure, ax = plt.subplots(figsize=(8, 5.5), layout="tight")
    bars(ax, table, variants, "In another place than with all levels, no mixing (%)")
    ax.legend(loc="lower right")
    save(figure, "layers")


def layers_map():
    """The rain from the Volta region, for two layers and for all levels."""
    panels = {
        "Two layers, mixing factor 3": ("africa", "layers", "2 layers"),
        "All levels, no mixing": ("africa", "layers", "all levels, kvf 0"),
        "All levels, boundary layer mixed": (
            "africa",
            "layers",
            "all levels, mixed boundary layer",
        ),
    }
    maps(panels, "layers_map", [-14, 6, 2, 17], (11, 3.2))


if __name__ == "__main__":
    (HERE / "figures").mkdir(exist_ok=True)
    everything = [boundary, mixing, blob, levels, layers, layers_map]
    for make in everything:
        if len(sys.argv) == 1 or make.__name__ in sys.argv[1:]:
            make()
    assert set(NAMES) <= set(CASES)
