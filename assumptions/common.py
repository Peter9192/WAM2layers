"""What all experiments share: the cases, the layers, a time loop, and a table with the results.

Each experiment is a script with a dictionary of variants: runs that differ in one choice. `run`
reads the original data hour by hour, in the order of the tracking, and does all variants next to
each other. So nothing has to be stored in between, and 65 layers fit in memory.

The physics is that of the package: this only calls its functions, see `track_interval`. Every run adds
a line to results.csv, and its maps go to the folder in RESULTS.
"""

import csv
import fcntl
import inspect
import subprocess
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import preprocessing as wamprep
from wam2layers import tracking
from wam2layers.datasets import era5
from wam2layers.io import load_region
from wam2layers.utils.grid import get_cell_sizes

HERE = Path(__file__).parent
DATA = HERE.parent.parent / "data-stress"
EIFEL_DATA = HERE.parents[2] / "WAM2layers/example-input-eiffel"  # the example on 4TU
RESULTS = DATA / "results"
TABLE = HERE / "results.csv"

GRAVITY = 9.80665
USUAL_BOUNDARY = era5.BOUNDARY  # 0.73 times the surface pressure, plus 74 hPa
ALL = list(range(73, 138))  # the levels of get_data.py

CASES = {
    # The flood of July 2021: where did the rain come from? Two weeks, 22 levels
    "eifel": {
        "folder": EIFEL_DATA,
        "levels": era5.LEVELS,
        "box": None,
        "region": EIFEL_DATA / "region-eiffel.nc",
        "backward": True,
        "period": ("2021-07-01T00", "2021-07-15T00"),
        "tagging": ("2021-07-13T00", "2021-07-15T00"),
    },
    # The same rain, but only the last four days, for which we have all levels
    "eifel-short": {
        "folder": DATA / "all-levels",
        "levels": ALL,
        "box": [-50, 30, 30, 60],
        "region": EIFEL_DATA / "region-eiffel.nc",
        "backward": True,
        "period": ("2021-07-11T00", "2021-07-15T00"),
        "tagging": ("2021-07-13T00", "2021-07-15T00"),
    },
    # Where does the water go that evaporates from Lake Volta and around it?
    "africa": {
        "folder": DATA / "all-levels",
        "levels": ALL,
        "box": [-30, 0, 40, 40],
        "region": [-1, 6.5, 1, 8],
        "backward": False,
        "period": ("2021-07-11T00", "2021-07-15T00"),
        "tagging": ("2021-07-11T00", "2021-07-12T00"),
    },
    # The same in the wet season of 1998, for two weeks, on 0.5°. Only the two layers, see get_volta_1998.py
    "africa-1998": {
        "wam_input": DATA / "volta-1998.nc",
        "region": [-1, 6.5, 1, 8],
        "backward": False,
        "period": ("1998-07-01T00", "1998-07-15T00"),
        "tagging": ("1998-07-01T00", "1998-07-03T00"),
    },
}


def read_hour(case, time):
    """Return the original levels at one time, with the pressure at their top and bottom."""
    case = CASES[case]
    data = era5.read(
        f"{case['folder']}/{era5.FILES}",
        time,
        "model_levels",
        case["levels"],
        clouds=False,
        box=case["box"],
    )
    every_level = era5.MODEL_LEVELS if case["levels"] == ALL else case["levels"]
    return add_edges(data.transpose("time", "level", ...), every_level)


def add_edges(data, all_levels):
    """Add the top and bottom of each level, and remove negative humidity.

    all_levels: also those that we don't have in the data, because there is no water
    """
    top, bottom = era5.level_edges(data.sp, all_levels)
    order = data.q.dims
    top, bottom = (x.sel(level=data.level).transpose(*order) for x in [top, bottom])
    # Slightly negative values are in ERA5 itself. Take that water from the level below, so that the
    # column keeps its total. Without this, thin layers create tracked water
    thickness = (bottom - top).values
    water = (data.q.values * thickness).astype(float)
    for k in range(water.shape[1] - 1):
        missing = np.minimum(water[:, k], 0)
        water[:, k] -= missing
        water[:, k + 1] += missing
    q = np.maximum(water / thickness, 1e-9)
    return data.assign(q=(order, q), top=top, bottom=bottom)


def find_boundary(data, boundary):
    """Return the pressure of a boundary between two layers [Pa].

    boundary: a factor of the surface pressure, or a factor and an offset [Pa], or the number of the
        lowest model level above it, or "half": where half of the water in the column is below
    """
    if isinstance(boundary, int):
        above = data.bottom.sel(
            level=data.level <= boundary
        )  # we may not have this one
        return above.isel(level=-1, drop=True)
    if boundary != "half":
        factor, offset = boundary if isinstance(boundary, tuple) else (boundary, 0)
        return factor * data.sp + offset
    water = (data.q * (data.bottom - data.top)).values
    above = np.cumsum(water, axis=1)  # from the top down, at the bottom of each level
    total = above[:, -1:]
    k = (above < total / 2).sum(
        axis=1, keepdims=True
    )  # the level with the boundary in it
    top, bottom, inside, until = (
        np.take_along_axis(x, k, axis=1)
        for x in [data.top.values, data.bottom.values, water, above]
    )
    pressure = bottom - (until - total / 2) / inside * (bottom - top)
    return data.sp.copy(data=pressure[:, 0])


def make_layers(
    data,
    boundaries=(USUAL_BOUNDARY,),
    levels=None,
    pressures=None,
    one_wind=None,
    right_total=False,
    coarsen=1,
):
    """Return the water in each layer, and its transport, at one time.

    Arguments:
        data: from `read_hour`
        boundaries: between the layers, from the surface up, see `find_boundary`. Or "levels": every level
            of the input is a layer
        levels: only use these model levels. As in era5.py, they then also count for the others
        pressures: interpolate to these pressure levels first [hPa], as if that is the input
        one_wind: number of a model level. If every level is a layer, all levels above it get
            the same wind, and all below it too: their average, weighted with the water
        right_total: correct the water and transport, such that the column has as much water as with
            all levels. This is what `clouds=True` does in the package, with the total in ERA5
        coarsen: average blocks of this number of cells in both directions
    """
    total = (data.q * (data.bottom - data.top)).sum("level") / GRAVITY
    if levels:
        kept = [x for x in levels if x in data.level]
        edges = ["top", "bottom"]
        data = add_edges(data.drop_vars(edges).sel(level=kept), levels)
    if pressures:
        layers = from_pressure_levels(data, pressures, boundaries)
    elif boundaries == "levels":
        water = (data.q * (data.bottom - data.top) / GRAVITY).rename(level="layer")
        u, v = (data[x].rename(level="layer") for x in ["u", "v"])
        if one_wind:
            above = water.layer <= one_wind
            u, v = (
                xr.where(
                    above,
                    (water * x).where(above).sum("layer")
                    / water.where(above).sum("layer"),
                    (water * x).where(~above).sum("layer")
                    / water.where(~above).sum("layer"),
                )
                for x in [u, v]
            )
        layers = xr.Dataset({"s": water, "fx": water * u, "fy": water * v})
        layers = layers.isel(layer=slice(None, None, -1))  # the lowest first
    else:
        pressure = [find_boundary(data, x) for x in boundaries]
        layers = wamprep.levels_to_layers(data, data.top, data.bottom, *pressure)
    if right_total:
        layers = layers * (total / layers.s.sum("layer"))
    return make_coarser(layers.assign(precip=data.precip, evap=data.evap), coarsen)


def make_coarser(data, cells):
    """Return the average of blocks of cells. What doesn't fit at the east and south is left out."""
    if cells == 1:
        return data
    return data.coarsen(latitude=cells, longitude=cells, boundary="trim").mean()


def from_pressure_levels(data, pressures, boundaries):
    """Return the layers as if the input was on pressure levels [hPa]: straight lines in between."""
    centre = ((data.top + data.bottom) / 2).values[0]
    below = {name: data[name].values[0] for name in ["q", "u", "v"]}
    columns = {name: [] for name in below}
    for pressure in np.array(pressures) * 100.0:
        k = np.clip((centre < pressure).sum(axis=0), 1, len(centre) - 1)[None]
        p0, p1 = (np.take_along_axis(centre, x, 0)[0] for x in [k - 1, k])
        part = np.clip((pressure - p0) / (p1 - p0), 0, 1)
        for name, x in below.items():
            x0, x1 = (np.take_along_axis(x, j, 0)[0] for j in [k - 1, k])
            columns[name].append(x0 + part * (x1 - x0))
    dims = ["time", "level", "latitude", "longitude"]
    on_pressure = xr.Dataset(
        {name: (dims, np.stack(x)[None]) for name, x in columns.items()},
        {d: data[d] for d in ["time", "latitude", "longitude"]}
        | {"level": np.array(pressures) * 100.0},
    )
    surface = data[["q", "u", "v"]].isel(level=-1, drop=True).assign(p=data.sp)
    pressure = [find_boundary(data, x) for x in boundaries]
    return wamprep.points_to_layers(on_pressure, surface, *pressure)


def close_interval(*layers):
    """Return the input of the tracking for one interval, from the layers at both times."""
    both = xr.concat(layers, "time", join="override").sortby("time")
    wam_input = wamprep.close_balance(era5.average_transport(both))
    order = ["time", "layer", "boundary", ...]
    return wam_input.transpose(*order, missing_dims="ignore")


def mix(tracked, water, groups):
    """Mix the tracked water completely within each group of layers.

    groups: for each layer (and perhaps each cell), the number of its group: 0, 1, ... Layers
        with number -1 stay as they are
    """
    groups = np.broadcast_to(groups, water.shape)
    mixed = np.where(groups < 0, tracked, 0)
    for group in range(groups.max() + 1):
        inside = groups == group
        fraction = (tracked * inside).sum(axis=0)
        fraction /= np.maximum((water * inside).sum(axis=0), 1e-9)
        mixed += fraction * water * inside
    return mixed


def measure_limits(fraction, step, limited):
    """Return how much tracked water moves, and how much it would be without the limits."""
    wind = fraction * (abs(step["eastward"]) + abs(step["northward"]))
    nearby = (fraction[:-1] + fraction[1:]) / 2  # on both sides of a boundary
    return {
        "wanted": wind.sum(),
        "moved": (wind * limited["flux_factor"]).sum(),
        "exchange": (nearby * abs(step["downward"])).sum(),
        "exchanged": (nearby * abs(limited["downward"])).sum(),
    }


def track_interval(
    wam_input,
    tracked,
    tag,
    backward,
    timestep=120,
    mixing=3,
    groups=None,
    advect=None,
):
    """Track through one interval, as in `tracking.track`. Returns the tracked water and totals.

    Arguments:
        groups: if given, mix the layers completely in each group after every step, see `mix`
        advect: another function for the wind. It gets the water in the cells as well
    """
    interval = tracking.get_interval(wam_input, 1)
    if backward:
        interval = tracking.reverse(interval)
    if tracked.size > 1e6:  # half the memory. The differences are about 0.001%
        interval = {name: x.astype("float32") for name, x in interval.items()}
        tracked, tag = tracked.astype("float32"), tag.astype("float32")
    times = wam_input.indexes["time"]
    n_steps = int(np.ceil((times[1] - times[0]).total_seconds() / timestep))
    totals = {}
    original = tracking.advect
    for step in tracking.split(interval, n_steps):
        limited = tracking.limit(step, mixing)
        if advect:
            tracking.advect = lambda *x, water=step["start"]: advect(*x, water=water)
        if "wanted" not in totals:  # only for the first step, to save time
            totals = measure_limits(tracked / step["start"], step, limited)
        tracked, amounts = tracking.track_step(tracked, limited, tag, backward, mixing)
        tracking.advect = original
        if groups is not None:
            tracked = mix(tracked, step["end"], groups)

        for name, water in amounts.items():
            totals[name] = totals.get(name, 0) + water
        lowest = limited["flux_factor"].min()
        totals["flux_factor"] = min(totals.get("flux_factor", 1), lowest)
    return tracked, totals


def read_intervals(case_name, layerings):
    """Go through the intervals of a case, in the order of the tracking.

    Arguments:
        layerings: a name for each set of arguments of `make_layers`

    Yields:
        the start and end of the interval, the original levels where it ends (where the tracking
        comes last), and for each layering the input of the tracking
    """
    case = CASES[case_name]
    hours = pd.date_range(*case["period"], freq="h")
    if case["backward"]:
        hours = hours[::-1]
    last = {}
    for previous, hour in pairwise([None, *hours]):
        if "wam_input" in case:  # it has the layers already
            if previous is not None:
                pair = xr.open_dataset(case["wam_input"]).sel(time=[previous, hour])
                yield previous, hour, None, dict.fromkeys(layerings, pair.load())
            continue
        levels = read_hour(case_name, hour)
        inputs = {}
        for name, settings in layerings.items():
            layers = make_layers(levels, **settings)
            if name in last:
                inputs[name] = close_interval(last[name], layers)
            last[name] = layers
        if inputs:
            yield previous, hour, levels, inputs


def run(case_name, experiment, variants):
    """Track all variants through the whole period, and store the results.

    Arguments:
        case_name: one of CASES
        experiment: name for the table, and for the folder with the maps
        variants: the settings of each run: those of `make_layers`, those of `track_interval`, and
            refine: divide each grid cell in this number of cells in both directions.
            groups can be "boundary layer"
    """
    case = CASES[case_name]
    tagging = [pd.Timestamp(x) for x in case["tagging"]]
    of_layers = inspect.signature(make_layers).parameters
    layerings = {  # variants with the same layers share them
        name: {k: v for k, v in settings.items() if k in of_layers}
        for name, settings in variants.items()
    }
    unique = {str(settings): settings for settings in layerings.values()}
    of_tracking = ["timestep", "mixing", "groups", "advect"]

    tracked, totals = {}, {name: {} for name in variants}
    for previous, hour, levels, inputs in read_intervals(case_name, unique):
        start, end = sorted([previous, hour])
        inside = tagging[0] <= start and end <= tagging[1]
        for name, settings in variants.items():
            wam_input = inputs[str(layerings[name])]
            region = load_region(
                case["region"], wam_input if levels is None else levels
            )
            region = make_coarser(
                region.astype(float), settings.get("coarsen", 1)
            ).values
            if "refine" in settings:
                wam_input = make_finer(wam_input, settings["refine"])
                region = repeat(region, settings["refine"])
            options = {k: settings[k] for k in of_tracking if k in settings}
            if isinstance(options.get("groups"), str):
                options["groups"] = below_boundary_layer(case_name, hour, levels)
            tracked.setdefault(name, np.zeros(wam_input.s.shape[1:]))
            tracked[name], amounts = track_interval(
                wam_input, tracked[name], region * inside, case["backward"], **options
            )
            add_up(totals[name], amounts)
        if hour.hour == 0:
            print(case_name, experiment, hour, flush=True)

    for name, settings in variants.items():
        grid = inputs[str(layerings[name])]
        maps = {"in_atmosphere": tracked[name], **totals[name]}
        store(case_name, experiment, name, settings, grid, maps)


def describe(settings):
    """Return the settings as text, with the name of a function and not all numbers of an array."""
    short = {}
    for name, value in settings.items():
        value = "two groups" if isinstance(value, np.ndarray) else value
        short[name] = getattr(value, "__name__", value)
    return str(short)


def add_up(totals, amounts):
    """Add the amounts of an interval to the totals. Of the flux factor, keep the lowest."""
    for name, water in amounts.items():
        if name == "flux_factor":
            totals[name] = min(totals.get(name, 1), water)
        else:
            totals[name] = totals.get(name, 0) + water


def repeat(field, n):
    """Divide each grid cell in n x n cells with the same value."""
    return np.repeat(np.repeat(field, n, axis=-2), n, axis=-1)


def make_finer(wam_input, n):
    """Divide each grid cell of the input in n x n cells. For `advect`, see c_diffusion.py."""
    coords = {"time": wam_input.time}
    for name in ["latitude", "longitude"]:
        centre = wam_input[name].values.astype(float)
        step = centre[1] - centre[0]
        offsets = (np.arange(n) + 0.5) / n - 0.5
        coords[name] = (centre[:, None] + offsets * step).flatten()
    return xr.Dataset(
        {
            k: (v.dims, repeat(v.values, n))
            for k, v in wam_input.items()
            if "latitude" in v.dims
        },
        coords,
    )


def below_boundary_layer(case_name, hour, data):
    """Return the groups for `mix`: 0 for model levels in the boundary layer, -1 for the others."""
    case = CASES[case_name]
    file = f"{case['folder']}/ERA5_{hour:%Y-%m-%d}_blh.nc"
    height = xr.open_dataarray(file).sel(valid_time=hour)
    height = height.sel(latitude=data.latitude, longitude=data.longitude).values
    # Pressure at that height, for air of 15 °C. The error is a few percent of the height
    top = data.sp.values[0] * np.exp(-GRAVITY * height / (287.06 * 288))
    centre = ((data.top + data.bottom) / 2).values[0, ::-1]  # the lowest first
    return np.where(centre > top, 0, -1)


def distance_to(grid, latitude, longitude):
    """Return the distance from each grid cell to a point [km]."""
    lat, lon = (np.radians(grid[x]) for x in ["latitude", "longitude"])
    lat0, lon0 = np.radians(latitude), np.radians(longitude)
    cosine = np.sin(lat) * np.sin(lat0)
    cosine = cosine + np.cos(lat) * np.cos(lat0) * np.cos(lon - lon0)
    return 6371 * np.arccos(cosine.clip(-1, 1)).transpose("latitude", "longitude")


def mean_distance(found, tagged, grid):
    """Return how far the water that we found is from the middle of the tagged region [km]."""
    latitude, longitude = np.meshgrid(grid.latitude, grid.longitude, indexing="ij")
    middle = [np.average(x, weights=tagged) for x in [latitude, longitude]]
    return np.average(distance_to(grid, *middle).values, weights=found)


def store(case, experiment, name, settings, grid, maps):
    """Write the maps of a run [mm], and a line in the table.

    maps: what `track_interval` returned, in kg per grid cell, and some totals
    """
    area = get_cell_sizes(grid)[0]
    shape = area.shape[0], grid.longitude.size
    sums = {k: np.sum(v) for k, v in maps.items()}
    names = ["found", "tagged", "left_domain", "in_atmosphere"]
    maps = {k: maps[k] if maps[k].ndim == 2 else maps[k].sum(axis=0) for k in names}
    if "refine" in settings:  # back to the original cells
        n = settings["refine"]
        blocks = {k: v.reshape(shape[0], n, shape[1], n) for k, v in maps.items()}
        maps = {k: v.sum(axis=(1, 3)) for k, v in blocks.items()}
    dims = ["latitude", "longitude"]
    output = xr.Dataset(
        {k: (dims, (v / area).astype("float32")) for k, v in maps.items()},
        {d: grid[d].values for d in dims},
    )
    file = RESULTS / case / experiment / f"{name}.nc"
    file.parent.mkdir(parents=True, exist_ok=True)
    output.to_netcdf(file)

    percent = ["found", "left_domain", "in_atmosphere", "lost", "gained"]
    git = ["git", "-C", str(HERE), "rev-parse", "--short", "HEAD:src"]
    held_back = {
        "wind_held_back": 1 - sums["moved"] / max(sums["wanted"], 1e-9),
        "exchange_held_back": 1 - sums["exchanged"] / max(sums["exchange"], 1e-9),
    }
    line = {
        "case": case,
        "experiment": experiment,
        "variant": name,
        **{k: f"{100 * sums[k] / sums['tagged']:.3f}" for k in percent},
        "distance_km": f"{mean_distance(maps['found'], maps['tagged'], grid):.1f}",
        "lowest_flux_factor": f"{sums['flux_factor']:.3g}",
        **{k: f"{100 * v:.3f}" for k, v in held_back.items()},
        "settings": describe(settings),
        "src": subprocess.check_output(git, text=True).strip(),
    }
    with open(TABLE, "a", newline="") as table:
        fcntl.flock(table, fcntl.LOCK_EX)  # several scripts can run at once
        writer = csv.DictWriter(table, line.keys())
        if table.tell() == 0:
            writer.writeheader()
        writer.writerow(line)
    print(line, flush=True)


def read_found(case, experiment, name):
    """Return the map of the water that we found in a run [kg per grid cell]."""
    output = xr.open_dataset(RESULTS / case / experiment / f"{name}.nc")
    return output.found * get_cell_sizes(output)[0]


def elsewhere(found, reference):
    """Return which part of the water is in another place [%], apart from how much we found."""
    a, b = found / found.sum(), reference / reference.sum()
    return 50 * float(abs(a - b).sum())
