"""Maps that can go into a paper. For anything else: results are normal xarray datasets."""

import matplotlib.pyplot as plt
import numpy as np
import shapely
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import FuncFormatter, MaxNLocator

from wam2layers.budget import _period, all_events, budget, totals
from wam2layers.grid import natural_earth, spacing
from wam2layers.settings import settings

REGION_COLOUR = "#d55e00"  # orange that everybody can tell from blue


def plot_map(result, ax=None, highest=None, colours="Blues"):
    """Map of where the water came from (backward) or where it rained out (forward), in mm.

    Arguments:
        result: from track() or track_each(). Many runs are added up
        ax: draw in these axes. For another projection, give cartopy axes
        highest: end of the colour scale in mm, to compare figures
        colours: name of a matplotlib colour map
    """
    runs = result.sizes.get("event")
    result = totals(all_events(result))
    backward = "tagged_precip" in result
    field = _found(result)
    levels = _levels(field * result.area, field, highest)
    if ax is None:
        _, ax = plt.subplots(figsize=_size(result), layout="constrained")
    image = _draw(ax, field, levels, colours, extend="both")
    _background(ax, result)
    bar = ax.figure.colorbar(
        image, ax=ax, orientation="horizontal", shrink=0.7, aspect=40, pad=0.03,
        label="evaporation that rained out in the region (mm)" if backward
        else "rain that evaporated in the region (mm)",
    )  # fmt: skip
    bar.set_ticks(levels, labels=[f"{level:g}" for level in levels])

    table = budget(result)
    found = table["%"][["the region itself", "other land", "other sea"]].sum()
    when = _period(
        *settings(result)["extra"].get("event_exact", settings(result)["track"]["event"])
    ).replace(" (whole days in UTC)", "")
    when = when.removeprefix("from ").removeprefix("on ")
    total = table["mm"]["total"]
    many = f", {runs} runs" if runs else ""
    ax.set_title(
        ("Sources of the rain of " if backward else "Destination of the evaporation of ")
        + when
        + many,
        loc="left",
        fontsize=11,
        pad=22,
    )
    ax.text(
        0, 1.02, f"Shown: {found:.0f}% of {total:.3g} mm. "
        f"{table['%']['outside the domain']:.0f}% "
        + ("came from outside the map, " if backward else "left the map, ")
        + f"{table['%']['still in the air']:.0f}% "
        + ("was in the air before." if backward else "stayed in the air."),
        transform=ax.transAxes, fontsize=9, color="#555555",
    )  # fmt: skip
    return ax.figure


def plot_difference(runs, highest=None):
    """Compare maps: the first run, and the difference of the others with the first one.

    Arguments:
        runs: dict with names and results of track()
        highest: end of the colour scale of the differences in mm
    """
    if len(runs) < 2:
        raise ValueError("Give at least two runs, for example {'default': a, 'no mixing': b}.")
    names = list(runs)
    results = [totals(all_events(r)) for r in runs.values()]
    if len({"tagged_precip" in r for r in results}) > 1:
        raise ValueError("Some of these runs are forward and others backward.")
    first = results[0]
    fields = [_found(r) for r in results]
    differences, notes = [], []
    for field in fields[1:]:
        same = field.shape == fields[0].shape and np.allclose(field.latitude, first.latitude)
        if not same:  # another grid: compare on the grid of the first run
            field = field.reindex(
                latitude=first.latitude,
                longitude=first.longitude,
                method="nearest",
                tolerance=max(spacing(field)),
            )
        differences.append(field - fields[0])
        notes.append("" if same else " (nearest cells)")
    if highest is None:
        highest = max(float(np.nanquantile(np.abs(d), 0.998)) for d in differences) or 1

    columns = min(2, len(runs))
    rows = -(-len(runs) // columns)
    width, height = _size(first)
    size = (9, 4.5 * (height - 1.3) / width * 2 / columns * rows + 0.3 * rows + 1)
    fig = plt.figure(figsize=size, layout="constrained")
    maps, bars = fig.subfigures(2, 1, height_ratios=[size[1] - 0.7, 0.7])
    axes = maps.subplots(rows, columns, squeeze=False, sharex=True, sharey=True).ravel()
    left, right = bars.subplots(1, 2)

    levels = _levels(fields[0] * first.area, fields[0])
    image = _draw(axes[0], fields[0], levels, "Blues", extend="both")
    bar = fig.colorbar(image, cax=left, orientation="horizontal", label=f"{names[0]} (mm)")
    bar.set_ticks(levels, labels=[f"{level:g}" for level in levels])
    axes[0].set_title(names[0], loc="left", fontsize=10)

    # Zero is in the middle of a white class, so that small differences stay white
    step = MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]).tick_values(0, highest)[1]
    n = int(np.ceil(highest / step))
    levels = (np.arange(-n, n + 2) - 0.5) * step
    for ax, name, note, difference in zip(axes[1:], names[1:], notes, differences):
        image = _draw(ax, difference, levels, "RdBu_r", extend="both")
        ax.set_title(f"{name} minus {names[0]}{note}", loc="left", fontsize=10)
    bar = fig.colorbar(image, cax=right, orientation="horizontal", label="difference (mm)")
    middles = np.arange(-n, n + 1) * step
    bar.set_ticks(middles, labels=[f"{m:g}" for m in middles])
    bar.ax.tick_params(length=0)
    for ax in axes[: len(runs)]:
        _background(ax, first)
    for i in range(len(runs), len(axes)):  # an empty place: the map above gets the labels
        axes[i].remove()
        axes[i - columns].tick_params(labelbottom=True)
    return fig


def _levels(water, field, highest=None):
    """Boundaries of the colours: 1, 2, 5, 10, ... in mm.

    Sources are often thin and wide: much water comes from cells with little each. So we add
    classes at the low end, until the cells that stay white have less than 5% of the water.
    """
    values, water = field.values.ravel(), water.values.ravel()
    if highest is None:
        highest = float(np.quantile(values[values > 0], 0.998)) if (values > 0).any() else 1
    nice = np.array([m * 10.0**e for e in range(-6, 5) for m in (1, 2, 5)])
    top = int(np.searchsorted(nice, highest * 1.0001)) - 1
    bottom = top - 1
    while bottom > top - 8 and water[values < nice[bottom]].sum() > 0.05 * water.sum():
        bottom -= 1
    return nice[max(bottom, 0) : top + 1]


def _found(result):
    return result.e_track if "e_track" in result else result.p_track


def _size(result):
    lat, lon = result.latitude.values, result.longitude.values
    shape = (lat.max() - lat.min()) / np.cos(np.deg2rad(lat.mean())) / (lon.max() - lon.min())
    return 7.5, float(np.clip(7.5 * shape, 2.5, 9)) + 1.3


def _draw(ax, field, levels, colours, extend):
    if colours == "Blues":
        colours = plt.get_cmap("Blues").with_extremes(under="white")
    else:
        colours = plt.get_cmap(colours)
    norm = BoundaryNorm(levels, colours.N, extend=extend)
    return ax.pcolormesh(
        field.longitude, field.latitude, field, cmap=colours, norm=norm, rasterized=True,
        **_transform(ax),
    )  # fmt: skip


def _transform(ax):
    if hasattr(ax, "projection"):  # cartopy axes
        import cartopy.crs

        return {"transform": cartopy.crs.PlateCarree()}
    return {}


def _background(ax, result):
    """Coastlines, borders, the outline of the region, and degrees along the axes."""
    dlat, dlon = spacing(result)
    lat, lon = result.latitude.values, result.longitude.values
    west, east = float(lon.min() - dlon / 2), float(lon.max() + dlon / 2)
    south, north = float(lat.min() - dlat / 2), float(lat.max() + dlat / 2)
    for name, style in {
        "land": dict(colors="#333333", linewidths=0.6),
        "borders": dict(colors="#888888", linewidths=0.3),
    }.items():
        lines = []
        for turn in (-360, 0, 360):  # also for maps across the date line
            view = shapely.box(west - turn, south, east - turn, north)
            shapes = natural_earth()[name]
            shapes = shapely.boundary(shapes) if name == "land" else shapely.union_all(shapes)
            for part in shapely.get_parts(shapely.intersection(shapes, view)):
                if part.geom_type == "LineString":
                    lines.append(shapely.get_coordinates(part) + [turn, 0])
        ax.add_collection(LineCollection(lines, **style, **_transform(ax)), autolim=False)

    region = settings(result)["track"]["region"]
    if isinstance(region, list):
        outline = _box(region, west)
    else:
        outline = _outline(result.region.values >= 0.5, lat, lon, dlat, dlon)
    ax.add_collection(
        LineCollection(outline, colors=REGION_COLOUR, linewidths=1.6, **_transform(ax)),
        autolim=False,
    )
    if hasattr(ax, "projection"):
        return
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_aspect(1 / np.cos(np.deg2rad((south + north) / 2)))
    ax.xaxis.set_major_locator(MaxNLocator(7, steps=[1, 2, 3, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: _degrees((x + 180) % 360 - 180, "EW")))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: _degrees(y, "NS")))
    ax.tick_params(labelsize=8, length=3)


def _box(box, west_of_map):
    """A box as a line with many points, so that it is also right in other projections."""
    west, south, east, north = box
    west = west_of_map + (west - west_of_map) % 360
    east = west + (east - box[0]) % 360
    x, y = np.linspace(west, east, 50), np.linspace(south, north, 50)
    corners = [(x, 0 * x + south), (0 * y + east, y), (x[::-1], 0 * x + north)]
    line = np.concatenate([np.column_stack(side) for side in [*corners, (0 * y + west, y[::-1])]])
    return [line]


def _outline(inside, lat, lon, dlat, dlon):
    """The sides of the cells between inside and outside the region."""
    padded = np.pad(inside, 1).astype(int)
    lines = []
    for j, i in np.argwhere(np.diff(padded[:, 1:-1], axis=0)):
        y = lat[0] + dlat / 2 - j * dlat
        lines.append([(lon[i] - dlon / 2, y), (lon[i] + dlon / 2, y)])
    for j, i in np.argwhere(np.diff(padded[1:-1], axis=1)):
        x = lon[0] - dlon / 2 + i * dlon
        lines.append([(x, lat[j] - dlat / 2), (x, lat[j] + dlat / 2)])
    return lines


def _degrees(value, letters):
    letter = letters[0] if value > 0 else letters[1] if value < 0 else ""
    return f"{abs(value):g}°{letter}"
