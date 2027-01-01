"""Read CMIP6 climate models from the cloud of Google, and prepare them for WAM2layers.

Pangeo put a part of CMIP6 there. You don't need an account, and only read the times that you need.
We use the table 6hrLev: humidity and wind every 6 hours, on all levels of the model. Each model has
its own levels, grid and calendar, and not all have rain and evaporation more often than daily. So
`preprocess` takes the best that there is, and writes in the attributes what that is.

What we found out about the models:
- There are three types of levels: a part of the surface pressure, with or without an offset, or a
  height. For a height we need the temperature too, to get the pressure.
- CESM2 has the levels of humidity from the surface upward, and those of wind from the top down.
- HadGEM3, UKESM1 and ACCESS have the wind in between the cells of the humidity, and on other levels.
- CNRM has two names for the same calendar.
- FGOALS-g3 has rows that are further apart beyond 59 degrees north and south. We can't use those.
- GFDL-CM4 has each variable on two grids.
- FGOALS-g3, NESM3, NorESM2 and SAM0 have 3:00, 9:00, 15:00 and 21:00 as times for (some of) their
  values, in the middle of 6 hours. But they say that it are values at one time. In NorESM2, the
  eastward wind has the end of those 6 hours instead. So we use that for all.
"""

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import preprocessing as wamprep
from wam2layers.provenance import describe_step
from wam2layers.utils.grid import ensure_longitude_range, select_domain

CATALOG = "https://storage.googleapis.com/cmip6/cmip6-zarr-consolidated-stores.csv"
CALENDAR = xr.coders.CFDatetimeCoder(use_cftime=True)  # models can have their own
INTERVAL = pd.Timedelta("6h")  # between two times in the data
BOUNDARY = 0.72878581, 7438.803223  # between the layers: factor of surface pressure, Pa
TOP = 5000  # Pa. There is almost no water above this, so we skip those levels
LATENT_HEAT = 2.45e6  # J kg-1
GRAVITY, GAS_CONSTANT = 9.81, 287.0  # m s-2, and J kg-1 K-1 for dry air

# Where we look for rain and evaporation: the first that exists
RAIN = [("3hr", "pr"), ("day", "pr"), ("Amon", "pr")]
EVAPORATION = [("3hr", "hfls"), ("day", "hfls"), ("Amon", "evspsbl")]
FREQUENCY = {"3hr": "3-hourly", "day": "daily", "Amon": "monthly"}


def find_runs(catalog):
    """Return a table with the runs that have humidity and wind, with what else they have.

    The index has the model, experiment, member and grid (some models have several). The columns are the variables, such as
    6hrLev.hus, with the address of the data.
    """
    catalog = catalog.sort_values("version")
    name = catalog.table_id + "." + catalog.variable_id
    runs = catalog.assign(name=name).pivot_table(
        index=["source_id", "experiment_id", "member_id", "grid_label"],
        columns="name",
        values="zstore",
        aggfunc="last",  # the newest version
    )
    return runs.dropna(subset=["6hrLev.hus", "6hrLev.ua", "6hrLev.va"])


def choose(run, options):
    """Return the table and variable of the first option that this run has."""
    for table, variable in options:
        if f"{table}.{variable}" in run.dropna():
            return table, variable
    raise ValueError(f"There is none of {options}")


def open_variable(url):
    """Open a variable of a run, with our names, and the first row in the north."""
    data = xr.open_zarr(
        url, chunks=None, storage_options={"token": "anon"}, decode_times=CALENDAR
    )
    names = {"lat": "latitude", "lon": "longitude", "lev": "level", "presnivs": "level"}
    data = data.rename(
        {old: new for old, new in names.items() if old in data.variables}
    )
    if (
        "klevp1" in data.dims
    ):  # IPSL gives the edges of the levels instead of the middle
        for name in ["ap", "b"]:
            edges = data[name].values
            data[name] = ("level", (edges[1:] + edges[:-1]) / 2)
    if data.time.dt.calendar == "proleptic_gregorian":
        # The same since 1582. CNRM has both names
        data = data.convert_calendar("standard", use_cftime=True)
    return data.sortby("latitude", ascending=False)


def select_times(data, start, end):
    """Return the data from start to end, if the values are for one moment every 6 hours."""
    times = data.indexes["time"]
    # The middle instead of the end, see the top of this file. The first time can be different
    if times[-1].hour % 6 == 3:
        data = data.assign_coords(time=times + INTERVAL / 2)
    wanted = xr.date_range(
        start, end, freq=INTERVAL, calendar=times.calendar, use_cftime=True
    )
    if not wanted.isin(data.indexes["time"]).all():
        raise ValueError(f"The data doesn't have all times from {start} to {end}")
    return data.sel(time=wanted)


def get_height(data):
    """Return the height of the levels above sea level."""
    return data.level + data.b * data.orog


def get_pressure(data, surface_pressure, temperature=None):
    """Return the pressure of the levels, if the surface pressure is this [Pa].

    Arguments:
        data: a variable on the levels of the model, with the numbers of its formula
        temperature: only needed for levels at some height [K]
    """
    if "ptop" in data:
        return data.ptop + data.level * (surface_pressure - data.ptop)
    if "orog" in data:  # the weight of the air between each level and the one below it
        height = get_height(data)
        below = height.shift(level=1).fillna(data.orog)
        colder = temperature.shift(level=1).fillna(temperature)
        mean = (temperature + colder) / 2
        layers = GRAVITY / GAS_CONSTANT * (height - below) / mean
        return surface_pressure * np.exp(-layers.cumsum("level"))
    a = data.ap if "ap" in data else data.a * data.p0
    b = data.b
    return a + b * surface_pressure


def read_profiles(run, name, start, end, box):
    """Return humidity or wind from the surface upward, without the levels that are too high."""
    data = open_variable(run[f"6hrLev.{name}"])
    if "orog" in data:
        data = data.sel(level=slice(0, 20_000))  # m
    else:
        pressure = get_pressure(data, 1e5).load()
        data = data.sortby(pressure, ascending=False)
        data = data.isel(level=slice(0, int((pressure > TOP).sum())))
    west, south, east, north = box
    larger = west, max(south - 3, -90), east, min(north + 3, 90)
    data = select_domain(ensure_longitude_range(data), larger)
    return select_times(data, start, end).drop_vars("time_bnds", errors="ignore").load()


def to_cells(wind, humidity):
    """Return the wind in the cells and on the levels of the humidity, if it isn't there yet."""
    grid = ["level", "latitude", "longitude"]
    if "orog" not in humidity:
        cells = {name: humidity[name] for name in grid[1:]}
        wind = wind.sel(cells, method="nearest", tolerance=1e-3)
        # The levels have the same order, but in CESM2 not the same numbers
        return wind.assign_coords({name: humidity[name].values for name in grid})
    # Continue around the world, for the cells between the last and the first column
    longitude = wind.longitude.values
    longitude = [longitude[-1] - 360, *longitude, longitude[0] + 360]
    wind = wind.pad(longitude=1, mode="wrap").assign_coords(longitude=longitude)
    return wind.interp({name: humidity[name] for name in grid})


def average_over_intervals(data, times):
    """Return rain or evaporation in the 6 hours before each time.

    With data every 3 hours, that is the mean of two values: interpolating to the middle does that.
    Otherwise, it is the value of that day or month.
    """
    middle = [time - INTERVAL / 2 for time in times]
    steps = data.indexes["time"]
    method = "linear" if steps[1] - steps[0] == INTERVAL / 2 else "nearest"
    if method == "linear":
        data = data.sel(time=slice(middle[0] - INTERVAL, middle[-1] + INTERVAL)).load()
        data = data.interp(time=middle)
    else:
        data = data.sel(time=middle, method="nearest").load()
    return data.assign_coords(time=times)


def preprocess(run, start, end, box):
    """Return the input for the tracking for one run.

    Args:
        run: a row of `find_runs`
        start, end: first and last time, such as 2010-07-10 and 2010-07-17
        box: west, south, east and north
    """
    humidity = read_profiles(run, "hus", start, end, box)
    choices = ["humidity and wind: 6-hourly, on the levels of the model"]

    # Surface pressure: often it is in the same file
    if "ps" in humidity:
        surface_pressure = humidity.ps
    elif "6hrLev.ps" in run.dropna():
        data = select_times(open_variable(run["6hrLev.ps"]), start, end)
        surface_pressure = ensure_longitude_range(data).ps
    else:
        raise ValueError("There is no surface pressure every 6 hours")

    temperature = None
    if "orog" in humidity:
        if "6hrLev.ta" in run.dropna():
            temperature = read_profiles(run, "ta", start, end, box).ta
            choices.append("pressure: from the height and temperature of the levels")
        else:
            # Close enough: 10 degrees more or less changes the thickness of a level by 4%
            temperature = (288 - 0.0065 * get_height(humidity)).clip(min=217)
            choices.append("pressure: from the height, with a standard temperature")

    west, south, east, north = box
    rows = (humidity.latitude >= south) & (humidity.latitude <= north)
    humidity = humidity.isel(latitude=rows)
    names = [x for x in ["ptop", "orog", "ap", "a", "p0", "b"] if x in humidity]
    levels = humidity[names].assign_coords(level=humidity.level)
    on_levels = {"q": humidity.hus}
    for ours, name in {"u": "ua", "v": "va"}.items():
        on_levels[ours] = to_cells(
            read_profiles(run, name, start, end, box)[name], humidity
        )

    # One time at a time, to save memory
    layers = []
    for time in humidity.time:
        profiles = xr.Dataset({k: x.sel(time=time) for k, x in on_levels.items()})
        ps = surface_pressure.sel(time=time).reindex_like(
            profiles, method="nearest", tolerance=1e-3
        )
        now = None
        if temperature is not None:
            now = (
                temperature.sel(time=time)
                if "time" in temperature.dims
                else temperature
            )
        pressure = get_pressure(levels, ps, now)
        # The edges are halfway the levels. The first one is the surface, and the last one 0
        halfway = (pressure + pressure.shift(level=-1)) / 2
        top = halfway.fillna(0)
        bottom = halfway.shift(level=1).fillna(ps)
        factor, offset = BOUNDARY
        both = wamprep.levels_to_layers(
            profiles.drop_vars(names, errors="ignore"),
            top,
            bottom,
            factor * ps + offset,
        )
        layers.append(both)
    layers = xr.concat(layers, "time")
    layers = layers.transpose("time", "layer", "latitude", "longitude")

    # The mean of the wind at the start and the end of each interval
    for name in ["fx", "fy"]:
        layers[name] = (layers[name] + layers[name].shift(time=1)) / 2

    # Rain and evaporation: kg m-2 s-1. Negative evaporation is dew, which we add to the rain
    surface = {}
    times = list(layers.indexes["time"])
    for ours, options in {"precip": RAIN, "evap": EVAPORATION}.items():
        table, name = choose(run, options)
        data = ensure_longitude_range(open_variable(run[f"{table}.{name}"]))[[name]]
        data = average_over_intervals(data, times)[name]
        data = data.reindex_like(layers, method="nearest", tolerance=1e-3).drop_vars(
            "height", errors="ignore"
        )
        surface[ours] = data / LATENT_HEAT if name == "hfls" else data
        choices.append(f"{ours}: {FREQUENCY[table]} {name}")
    layers["precip"] = surface["precip"].clip(min=0) - surface["evap"].clip(max=0)
    layers["evap"] = surface["evap"].clip(min=0)

    wam_input = wamprep.close_balance(layers.astype("float64").reset_coords(drop=True))
    about = humidity.attrs
    source = "CMIP6, {institution_id} {source_id}, {experiment_id}, {variant_label}"
    credit = {
        "source": source.format(**about),
        "license": about.get("license", ""),
        "references": f"{about['further_info_url']}, from {run['6hrLev.hus']}",
    }
    settings = {"start": start, "end": end, "box": box, "boundary": BOUNDARY}
    wam_input = wamprep.apply_conventions(
        wam_input,
        title="CMIP6 data on model levels",
        credit=credit,
        history=describe_step("cloud_cmip6.preprocess", **settings),
    )
    wam_input.attrs["comment"] = "; ".join(choices)
    wamprep.check_input(wam_input, box)
    return wam_input
