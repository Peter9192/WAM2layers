"""Questions that move, and the same question to several sources.

    path = storm(pressure, start=(28, 162))          # where the lowest pressure goes
    tag = around(path, forcing, 700)                 # everything within 700 km of it
    answers = ask({"ERA5": era5, "NCEP": ncep}, lambda forcing: around(path, forcing, 700))
    print(compare(answers))
    draw(answers, path=path, land=land).savefig("storm.png")

A question is a function of the forcing, because every source has its own grid and times. It
returns a tag, or a dict of them. A path is a dataset with latitude and longitude along time;
make it from a pressure field, from a list of positions, or from a hurricane database.
"""

import numpy as np
import xarray as xr

from .. import budget, misplaced, track
from ..forcing import intervals
from .sources import regrid

RADIUS = 6371.0  # km, of the earth


def distance(latitude, longitude, latitude2, longitude2):
    """In km, over the globe. The date line and the poles need nothing special."""
    a, b, x, y = (np.deg2rad(v) for v in (latitude, latitude2, longitude, longitude2))
    part = np.sin((b - a) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin((y - x) / 2) ** 2
    return 2 * RADIUS * np.arcsin(np.sqrt(part.clip(0, 1)))


def path(times, latitude, longitude):
    """Positions along time, for example from a hurricane database."""
    times = np.asarray(times, "datetime64[ns]") if isinstance(times[0], str) else times
    return xr.Dataset(
        {"latitude": ("time", latitude), "longitude": ("time", longitude)}, {"time": times}
    ).astype(float)


def storm(pressure, start, fastest=130):
    """Follow the lowest pressure from a first position (latitude, longitude).

    pressure: [time, latitude, longitude]; begin it at the time of that position. Each next
    centre is the lowest pressure that a storm can reach at `fastest` km per hour.
    """
    here, found = start, []
    hours = np.block([3, intervals(pressure.time) / 3600])
    for field, wait in zip(pressure, hours):
        away = distance(here[0], here[1], field.latitude, field.longitude)
        near = field.where(away <= fastest * wait)
        if near.isnull().all():
            raise ValueError(f"The storm leaves the area at {field.time.values}")
        lowest = near.isel(near.argmin(("latitude", "longitude")))
        here = float(lowest.latitude), float(lowest.longitude)
        found.append((*here, float(lowest)))
    latitude, longitude, low = np.array(found).T
    return path(pressure.time.values, latitude, longitude).assign(pressure=("time", low))


def around(path, forcing, km, fine=5):
    """The part of each cell within a distance of a moving point [time, latitude, longitude].

    Rain counts for the interval before its time, so the point is taken in the middle of that
    interval. Before and after the path, nothing is tagged. fine: a cell is judged by fine x fine points.
    """
    ends = seconds(forcing.time, path.time)
    middle = ends - np.block([ends[1] - ends[0], np.diff(ends)]) / 2
    times = seconds(path.time, path.time)
    lat = np.interp(middle, times, path.latitude)
    lon = np.interp(middle, times, np.unwrap(path.longitude, period=360))  # not around the earth
    inside = (middle >= times[0]) & (middle <= times[-1])
    if not inside.any():
        raise ValueError("The path has no times in common with the forcing")
    offsets = (np.arange(fine) + 0.5) / fine - 0.5
    y, x = (
        (v.values[:, None] + offsets * abs(np.gradient(v.values))[:, None]).ravel()
        for v in (forcing.latitude, forcing.longitude)
    )
    mask = np.zeros((len(ends), len(forcing.latitude), len(forcing.longitude)))
    for i in np.flatnonzero(inside):
        near = distance(lat[i], lon[i], y[:, None], x) <= km
        mask[i] = near.reshape(mask.shape[1], fine, mask.shape[2], fine).mean((1, 3))
    if not mask.any():
        raise ValueError("The path stays outside the area of the forcing")
    return xr.DataArray(mask, {n: forcing[n] for n in ("time", "latitude", "longitude")})


def seconds(times, since):
    """Seconds since the first time of `since`, in any calendar."""
    first = since.values[0]
    return intervals(xr.DataArray([first, *times.values])).cumsum()


def ask(sources, question, evaporation=False, **settings):
    """The same question to several forcings: {name: output}.

    question: a function of the forcing that gives the tag. evaporation: follow that instead of
    rain. settings: as for `track`, the same for all.
    """
    what = "evaporation" if evaporation else "rain"
    return {
        name: track(forcing, **{what: question(forcing)}, **settings)
        for name, forcing in sources.items()
    }


def compare(answers, step=5.0):
    """A table: where the water went, and which part of the first answer lies elsewhere in the others.

    The maps go to cells of `step` degrees first, for the part of the earth that all have.
    """
    table = {}
    maps = {name: coarse(output, step) for name, output in answers.items()}
    first, *others = maps.values()
    known = np.isfinite(first)
    for other in others:
        known = known & np.isfinite(other)
    for name, output in answers.items():
        kg = budget(output)
        row = {
            n: float((kg[n] / kg.tagged).sum()) for n in ("found", "edge", "in_air", "unexplained")
        }
        other = maps[name].where(known, 0)
        row = {"tagged (km3)": float(kg.tagged.sum() / 1e12)} | row
        table[name] = row | {"misplaced": misplaced(first.where(known, 0), other)}
    rows = xr.DataArray([list(r.values()) for r in table.values()], dims=("source", "part"))
    return rows.assign_coords(source=list(table), part=list(row) + ["misplaced"]).to_pandas()


def coarse(output, step):
    """The water found, in kg, in cells of `step` degrees over the whole earth."""
    found = output.found if "tag" not in output.dims else output.found.sum("tag")
    lat, lon = np.arange(90 - step / 2, -90, -step), np.arange(-180 + step / 2, 180, step)
    order = np.unwrap(found.longitude, period=360)
    mean = regrid(found.assign_coords(longitude=order), lat, lon)
    return mean * np.cos(np.deg2rad(mean.latitude))


def draw(answers, path=None, land=None, title="", days=None):
    """A map of the water found per source with the same colours, and what happened to the rest."""
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(5.2 * len(answers) + 3.4, 5.2), layout="constrained")
    axes = fig.subplots(1, len(answers) + 1, width_ratios=[5] * len(answers) + [2.6])
    maps = {n: (o.found if "tag" not in o.dims else o.found.sum("tag")) for n, o in answers.items()}
    # Colours up to a value that 1% of the water is above: a few cells must not hide the rest
    highest = max(float(m.where(m > 0).quantile(0.99)) for m in maps.values())
    middle = 0.0
    if path is not None:
        middle = float(np.unwrap(path.longitude, period=360).mean())
    for ax, (name, found) in zip(axes, maps.items()):
        lon = (found.longitude.values - middle + 180) % 360 - 180 + middle
        found = found.assign_coords(longitude=lon).sortby("longitude")
        picture = ax.pcolormesh(
            found.longitude,
            found.latitude,
            found.where(found > highest / 200),
            cmap="YlGnBu",
            vmin=0,
            vmax=highest,
        )
        limits = ax.get_xlim(), ax.get_ylim()
        if land is not None:
            x = (land.longitude.values - middle + 180) % 360 - 180 + middle
            coast = land.assign_coords(longitude=x).sortby("longitude")
            ax.contour(coast.longitude, coast.latitude, coast, [0.5], colors="0.45", linewidths=0.7)
        if path is not None:
            x = np.unwrap(path.longitude, period=360)
            x = x - 360 * np.round((x.mean() - middle) / 360)
            ax.plot(x, path.latitude, color="#c8401f", lw=1.6)
            ax.plot(x[-1], path.latitude[-1], "o", color="#c8401f", ms=5)
        ax.set(xlim=limits[0], ylim=limits[1], title=name)
        ax.xaxis.set_major_formatter(lambda v, _: degrees((v + 180) % 360 - 180, "E", "W"))
        ax.yaxis.set_major_formatter(lambda v, _: degrees(v, "N", "S"))
    fig.colorbar(
        picture,
        ax=list(axes[:-1]),
        location="bottom",
        shrink=0.5,
        aspect=40,
        extend="max",
        label="evaporation or rain that was found (mm)",
    )
    bars(axes[-1], compare(answers))
    fig.suptitle(title)
    return fig


def bars(ax, table):
    """What happened to the tagged water. Unexplained water has a sign: below 0, more tagged
    water vanishes from the data than appears, and the other parts add up to more than 100%."""
    colours = dict(found="#2a78b8", edge="#8fb9d9", in_air="#d9d4c7", unexplained="#c8401f")
    words = dict(edge="through the edge", in_air="still in the air")
    for i, (_, row) in enumerate(table.iterrows()):
        right = 0.0
        for part, colour in colours.items():
            start = 0.0 if row[part] < 0 else right
            ax.bar(
                i,
                row[part],
                bottom=start,
                color=colour,
                width=0.6,
                label=words.get(part, part) if i == 0 else None,
            )
            if abs(row[part]) > 0.04:
                dark = dict(
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if part in ("found", "unexplained") else "black",
                )
                ax.text(i, start + row[part] / 2, f"{row[part]:.0%}", **dark)
            right += max(row[part], 0)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xticks(
        range(len(table)), [name.replace(" (", "\n(") for name in table.index], fontsize=9
    )
    ax.tick_params(axis="x", length=0)
    ax.set(yticks=[], title="All the tagged water")
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2)


def degrees(value, positive, negative):
    if value in (0, -180, 180):
        return f"{abs(value):g}°"
    return f"{abs(value):g}°{positive if value > 0 else negative}"
