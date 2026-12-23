"""The figures of the report."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # tested for colour blindness
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("d", ["#0f4a96", "#6aabf1", "#efefef", "#f18a59", "#a8321a"])
STYLE = {
    "font.size": 9, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titlelocation": "left", "legend.frameon": False,
}  # fmt: skip


def convergence(tables, path):
    """tables: {case: (spacings, {model: errors})}."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(tables), figsize=(9.5, 3.6), sharey=True, layout="constrained")
        for ax, (title, (spacings, errors)) in zip(axes, tables.items()):
            for (name, values), color, marker in zip(errors.items(), COLORS, "osD^"):
                ax.loglog(spacings, 100 * np.array(values), color=color, marker=marker, lw=2, label=name)
            if errors["main"][0] < 2 * errors["main, balance corrected"][0]:
                ax.text(0.03, 0.97, "the first three coincide", transform=ax.transAxes, va="top", color=SOFT)
            for order in (1, 3):
                x = np.array([spacings[-1], spacings[-1] * 2])
                y = {1: 4.0, 3: 0.02}[order] * (x / x[0]) ** order
                ax.loglog(x, y, color=SOFT, lw=1, ls=":")
                ax.annotate(f"order {order}", (x[1], y[1]), color=SOFT, xytext=(3, 0), textcoords="offset points")
            ax.set(title=title, xlabel="grid spacing [degrees]")
            ax.set_xticks(spacings, [f"{x:g}" for x in spacings])
            ax.minorticks_off()
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("error in tagged water [% of the total]")
        fig.legend(*axes[0].get_legend_handles_labels(), ncols=4, loc="outside lower center")
        fig.savefig(path, dpi=110)
        plt.close(fig)


def maps(case, fields, path, difference, land=None):
    """fields: {title: evaporation that ends as tagged rain [mm]}; difference: (title, a, b)."""
    with plt.rc_context(STYLE):
        columns = 2 if len(case.lon) > 1.5 * len(case.lat) else 4
        rows = int(np.ceil((len(fields) + 1) / columns))
        height = 2.35 * rows if columns == 2 else 3.4
        fig, axes = plt.subplots(
            rows, columns, figsize=(9.5, height), layout="constrained", sharex=True, sharey=True, squeeze=False
        )
        top = np.percentile(next(iter(fields.values())), 99.7)
        title, a, b = difference
        limit = np.percentile(abs(fields[a] - fields[b]), 99.7)
        panels = [(t, f, BLUES, 0, top) for t, f in fields.items()]
        panels.append((title, fields[a] - fields[b], DIVERGING, -limit, limit))
        for ax, (title, field, cmap, low, high) in zip(axes.ravel(), panels):
            im = ax.pcolormesh(case.lon, case.lat, field, cmap=cmap, vmin=low, vmax=high, rasterized=True)
            if land is not None:
                ax.contour(case.lon, case.lat, land, [0.5], colors=SOFT, linewidths=0.6)
            ax.contour(case.lon, case.lat, case.tag, [0.5], colors=INK, linewidths=1.2)
            ax.set(title=title)
            ax.set_aspect(1 / np.cos(np.radians(case.lat.mean())))
            fig.colorbar(
                im, ax=ax, label="mm", extend="both" if low < 0 else "max", shrink=0.9,
                location="right" if columns == 2 else "bottom",
            )  # fmt: skip
        for ax in axes.ravel()[len(panels):]:
            ax.axis("off")
        for ax in axes[-1]:
            ax.set_xlabel("longitude [° east]")
        for ax in axes[:, 0]:
            ax.set_ylabel("latitude [° north]")
        fig.savefig(path, dpi=100)
        plt.close(fig)


def bars(groups, path):
    """groups: [(label, kind, misplaced [%], change in land fraction [points])]."""
    kinds = list(dict.fromkeys(kind for _, kind, *_ in groups))
    y = np.arange(len(groups))[::-1]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, 2, figsize=(9.5, 0.27 * len(groups) + 1.3), sharey=True, layout="constrained"
        )
        for ax, column, label in zip(
            axes, (2, 3), ("part of the source in another place [%]", "change in rain from land [% of the rain]")
        ):
            values = np.array([g[column] for g in groups])
            for kind, color in zip(kinds, COLORS):
                here = np.array([g[1] == kind for g in groups])
                ax.barh(y[here], values[here], color=color, height=0.65, label=kind)
            pad = 0.02 * (values.max() - min(values.min(), 0))
            for yy, v in zip(y, values):
                text = f"{v:.1f}" if column == 2 else f"{v:+.1f}"
                ax.text(v + (pad if v >= 0 else -pad), yy, text, va="center", ha="left" if v >= 0 else "right", fontsize=8)
            ax.axvline(0, color=SOFT, lw=0.8)
            ax.margins(x=0.12)
            ax.set_xlabel(label)
            ax.tick_params(left=False)
            ax.spines["left"].set_visible(False)
        axes[0].set_yticks(y, [g[0] for g in groups], color=INK)
        fig.legend(*axes[0].get_legend_handles_labels(), ncols=len(kinds), loc="outside lower center")
        fig.savefig(path, dpi=110)
        plt.close(fig)
