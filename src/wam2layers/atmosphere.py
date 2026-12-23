"""The reader: any files to an atmosphere on levels, in one set of units and signs.

    q (kg/kg), u, v (m/s), p_top, p_bottom (Pa)    [time, level, latitude, longitude]
    ps (Pa), rain, evaporation (kg m-2 s-1)        [time, latitude, longitude]

Levels go from the top down, latitude from north to south, longitude from -180 to 180.
Units, order and intervals are read from the files. No dataset is named here, only in
recipes/. What can't be right is an error that names the variable of the user.
"""

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from glob import glob
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xarray as xr

from .forcing import G, intervals


class DataError(ValueError):
    """The data can't be right."""


# Unit in the file, without spaces, ^ and ** -> (factor, our unit)
LATENT_HEAT = 2.45e6  # J/kg, at about 20 degrees; 2.5e6 at 0 and 2.4e6 at 50 degrees
SPECIFIC, SPEED, FLUX, AMOUNT = "kg/kg", "m/s", "kg m-2 s-1", "kg m-2"
UNITS = {
    "kg/kg": (1, SPECIFIC), "kgkg-1": (1, SPECIFIC), "1": (1, SPECIFIC),
    "g/kg": (1e-3, SPECIFIC), "gkg-1": (1e-3, SPECIFIC),
    "Pa": (1, "Pa"), "hPa": (100, "Pa"), "mbar": (100, "Pa"), "millibars": (100, "Pa"),
    "m/s": (1, SPEED), "ms-1": (1, SPEED),
    "kgm-2s-1": (1, FLUX), "mm/day": (1 / 86400, FLUX), "mmday-1": (1 / 86400, FLUX),
    "W/m2": (1 / LATENT_HEAT, FLUX), "Wm-2": (1 / LATENT_HEAT, FLUX),
    "kgm-2": (1, AMOUNT), "mm": (1, AMOUNT),
    "m": (1000, AMOUNT), "mofwaterequivalent": (1000, AMOUNT),
}  # fmt: skip

# Our unit, and between which values the largest one lies on any normal day
EXPECTED = {
    "q": (SPECIFIC, 5e-4, 0.05), "surface q": (SPECIFIC, 1e-4, 0.05),
    "u": (SPEED, 1, 200), "v": (SPEED, 1, 200),
    "surface u": (SPEED, 0.1, 100), "surface v": (SPEED, 0.1, 100),
    "surface_pressure": ("Pa", 5e4, 1.2e5), "total_water": (AMOUNT, 1, 120),
    "rain": (FLUX, 1e-6, 0.1), "evaporation": (FLUX, 1e-6, 1e-3),
}  # fmt: skip

NAMES = {  # ours: what others call it
    "time": ["valid_time"],
    "latitude": ["lat"],
    "longitude": ["lon"],
    "level": ["plev", "lev", "model_level", "pressure_level"],
}


@dataclass
class Recipe:
    """Which variable is what: a name in the files, or a function of all variables."""

    q: str | Callable
    u: str | Callable
    v: str | Callable
    rain: str | Callable
    evaporation: str | Callable  # upward is positive; dew may be negative
    surface_pressure: str | Callable
    surface: dict = field(default_factory=dict)  # q, u, v near it, for pressure levels
    total_water: str | None = None  # not everybody has it
    edges: Callable | None = None  # (level, ps) -> p_top, p_bottom; not for pressures
    prepare: Callable | None = None  # dataset -> dataset, for each file, comes first


def open_atmosphere(data, recipe, trust=()):
    """The atmosphere from files (a pattern or a list) or a dataset.

    trust: names in the files whose size is right, although it looks wrong.
    """
    files = data
    if isinstance(data, (str, Path)):
        files = sorted(glob(str(data)))
    files = [files] if isinstance(files, xr.Dataset) else list(files)
    if not files:
        raise FileNotFoundError(f"No files for {data}")
    pieces = {}
    for file in files:
        if not isinstance(file, xr.Dataset):
            file = xr.open_dataset(file)
        file = conventions(recipe.prepare(file) if recipe.prepare else file)
        for name in file.data_vars:
            pieces.setdefault(name, []).append(file[name])
    native = {n: xr.concat(p, "time") if len(p) > 1 else p[0] for n, p in pieces.items()}

    def get(source, meaning):
        if not callable(source) and source not in native:
            raise DataError(f"No '{source}' ({meaning}) in the data: {sorted(native)}")
        try:
            values = source(SimpleNamespace(**native)) if callable(source) else native[source]
        except AttributeError as error:
            raise DataError(f"For {meaning}: {error}. There is {sorted(native)}") from error
        name = source if isinstance(source, str) else f"{meaning} (calculated)"
        return in_our_units(values.load(), name, meaning, trust)

    air = {n: get(getattr(recipe, n), n) for n in "quv"}
    ps = air["ps"] = get(recipe.surface_pressure, "surface_pressure")
    unit = UNITS.get(air["q"].level.attrs.get("units", ""), (0, ""))
    if unit[1] == "Pa":
        air |= {f"surface {n}": get(recipe.surface[n], f"surface {n}") for n in "quv"}
    has_total = recipe.total_water in native
    if has_total:
        air["total"] = get(recipe.total_water, "total_water")
    evaporation, rain = get(recipe.evaporation, "evaporation"), get(recipe.rain, "rain")
    if evaporation.mean() < 0:
        raise DataError("Evaporation is negative on average; is upward negative in the data?")
    # Dew counts as rain. Split it off before taking means of longer intervals: afterwards
    # it has cancelled against evaporation.
    times = air["q"].time
    air["dew"] = over_intervals(-evaporation.clip(max=0), times, "evaporation")
    air["evaporation"] = over_intervals(evaporation.clip(0), times, "evaporation")
    air["rain"] = over_intervals(rain.clip(0), times, "rain")
    air = on_one_grid(air)

    ps = air.ps
    if unit[1] == "Pa":
        air = around_pressures(air.assign_coords(level=air.level * float(unit[0])))
    elif recipe.edges:
        top, bottom = recipe.edges(air.level, ps)
        air = air.assign(p_top=top, p_bottom=bottom)
    else:
        raise DataError("The levels aren't pressures; the recipe needs `edges` for them")
    air = air.transpose("time", "level", "latitude", "longitude")
    order = np.argsort(air.p_bottom.mean(("time", "latitude", "longitude")).values)
    air = air.isel(level=order)
    thick = (air.p_bottom - air.p_top).clip(0)
    wet = {n: air[n].where(thick > 0, 0) for n in "quv"}  # below the ground may be NaN
    water = no_negative_water(wet["q"] * thick / G)
    if has_total:  # with clouds; and it corrects for levels that are left out
        water = water * air.total / water.sum("level")
    wet["q"] = (water * G / thick.where(thick > 0)).fillna(0)
    if any(np.isnan(x).any() for x in wet.values()):
        raise DataError("Missing values in the humidity or the wind above the ground")
    fluxes = dict(rain=air.rain + air.dew, evaporation=air.evaporation)
    atmosphere = air[["p_top", "p_bottom", "ps"]].assign(wet | fluxes)
    water = "with clouds (total water)" if has_total else "vapour only"
    atmosphere.attrs = dict(water=water, trusted=", ".join(trust))
    return atmosphere


def conventions(data):
    """Our names for the coordinates, and our order."""
    for ours, others in NAMES.items():
        for name in others:
            if name in data.coords and ours not in data.coords:
                data = data.rename({name: ours})
    if missing := [n for n in ("latitude", "longitude", "time") if n not in data.coords]:
        raise DataError(f"No coordinate for {', '.join(missing)}: {list(data.coords)}")
    bounds = data.time.attrs.get("bounds", data.time.encoding.get("bounds"))
    if bounds in data:
        begin, end = data[bounds].values.T
        data = data.assign_coords(begin=("time", begin), end=("time", end))
    keep = {*NAMES, "begin", "end"}
    data = data.drop_vars([n for n in data.variables if n == bounds or
                           (n in data.coords and n not in keep)])  # fmt: skip
    data = data.assign_coords(longitude=(data.longitude + 180) % 360 - 180)
    data = data.sortby("longitude").sortby("latitude", ascending=False)
    lon = data.longitude.values
    gaps = np.diff(lon)
    if len(lon) > 2 and gaps.max() > 1.5 * np.median(gaps):  # across the date line
        data = data.assign_coords(longitude=lon + 360 * (lon <= lon[gaps.argmax()]))
    return data.sortby("longitude")


def in_our_units(values, name, meaning, trust):
    """The variable in our units, if its unit is known and its size is possible."""
    wanted, low, high = EXPECTED[meaning]
    unit = values.attrs.get("units", "none")
    plain = unit.replace(" ", "").replace("^", "").replace("**", "")
    if plain not in UNITS:
        raise DataError(f"'{name}': unit '{unit}' isn't known; expected e.g. {wanted}")
    factor, found = UNITS[plain]
    if found == AMOUNT and wanted == FLUX:  # an amount in each interval of its own times
        if values.sizes["time"] < 2:
            raise DataError(f"'{name}' has one time, so its interval isn't known")
        factor, found = factor / intervals(values.time).min(), FLUX
    if found != wanted:
        raise DataError(f"'{name}' is in {unit}, but {meaning} should be in {wanted}")
    values = values.astype(float) * factor
    largest, lowest = float(abs(values).max()), float(values.min())
    problem = ""
    if not low <= largest <= high:
        problem = f"largest value {largest:.3g} {wanted}; expected {low:g} to {high:g}"
    elif meaning[-1] not in "uv" and meaning != "evaporation" and lowest < -largest / 100:
        problem = f"has negative values, down to {lowest:.3g} {wanted}"
    if problem and name not in trust:
        raise DataError(f"'{name}': {problem}. If it is right, use trust=['{name}']")
    if problem:
        warnings.warn(f"'{name}': {problem}", stacklevel=4)
    return values


def over_intervals(rate, times, name):
    """Mean fluxes over the intervals that end at the times of the weather.

    Bounds in the file say what a value covers. Without them, a value with the time of the
    weather covers the interval before (ERA5), and one with a time in between lies in
    the middle of its interval (CMIP). A mix of both could be either, so it is an error.
    """
    first = times.values[0]
    seconds = lambda t: intervals(xr.DataArray([first, *t])).cumsum()
    label, end = seconds(rate.time.values), seconds(times.values)
    start = np.array([end[0] - (end[1] - end[0]), *end[:-1]])
    if "begin" in rate.coords:
        begin, stop = seconds(rate.begin.values), seconds(rate.end.values)
    elif len(label) == len(end) and (label == end).all():
        return rate
    elif np.isin(label, end).any():
        raise DataError(f"The {name} has other times than the wind, and no bounds: does a "
                        "value cover the time before it, or around it?")  # fmt: skip
    else:
        half = np.diff(label).min() / 2
        begin, stop = label - half, label + half
    overlap = np.minimum(stop, end[:, None]) - np.maximum(begin, start[:, None])
    weight = overlap.clip(0) / (end - start)[:, None]
    covered = abs(weight.sum(1) - 1) < 1e-6
    if not covered[1:].all():
        when = times.values[1:][~covered[1:]][0]
        raise DataError(f"The {name} doesn't cover the interval that ends at {when}")
    weight = xr.DataArray(weight, dims=("new", "time"))
    mean = (rate.drop_vars(("begin", "end", "time"), errors="ignore") * weight).sum("time")
    return mean.where(xr.DataArray(covered, dims="new")).rename(new="time").assign_coords(
        time=times.values
    )  # fmt: skip


def on_one_grid(fields):
    """All in one dataset. Times and levels that some don't have are left out."""
    fields = {n: x.drop_vars(("begin", "end"), errors="ignore") for n, x in fields.items()}
    air = xr.merge([x.rename(n) for n, x in fields.items()], join="inner")
    for name, x in fields.items():
        if any(x.sizes[d] != air.sizes[d] for d in ("latitude", "longitude")):
            raise DataError(f"'{name}' has another grid than the rest")
    return air


def around_pressures(air):
    """The air that each pressure level stands for: halfway to its neighbours.

    The air between the lowest level and the ground is split halfway, and its lower half
    is an extra level with the values near the ground. A level below the ground gets no
    air. Above the highest level, the humidity goes down to 0 at the top of the
    atmosphere; that adds as much as half the air up to that level.
    """
    levels, ps = air[["q", "u", "v"]].sortby("level"), air.ps
    p = levels.level
    below = np.minimum(p.shift(level=-1).fillna(np.inf), ps)  # next level, or the ground
    bottom = (p + below) / 2
    top = bottom.shift(level=1).fillna(p[0] / 2)
    above = p < ps
    levels = levels.assign(p_top=top.where(above, ps), p_bottom=bottom.where(above, ps))
    low = xr.Dataset({n: air[f"surface {n}"] for n in "quv"})
    low = low.assign(p_top=bottom.where(above).max("level"), p_bottom=ps)
    columns = xr.concat([levels, low.expand_dims(level=[np.inf])], "level", coords="minimal")
    return air.drop_vars(["q", "u", "v", "level"]).assign(columns)


def no_negative_water(water):
    """Move negative water to the level below, from the top down.

    ERA5 has a little negative humidity high in the air. In two thick layers it cancels,
    but in thin ones the tagged part of almost no water becomes huge. What is still
    negative at the ground is set to 0; only that changes the total.
    """
    values = water.values.copy()  # [time, level, latitude, longitude]
    for k in range(values.shape[1] - 1):
        lack = np.minimum(values[:, k], 0)
        values[:, k] -= lack
        values[:, k + 1] += lack
    return water.copy(data=values.clip(0))


def humidity(dewpoint, pressure):
    """Specific humidity (kg/kg) from the dew point (K) and the pressure (Pa).

    Teten's formula over water; IFS documentation CY47R3, part IV, equations 7.4 and 7.5.
    """
    vapour = 611.21 * np.exp(17.502 * (dewpoint - 273.15) / (dewpoint - 32.19))
    ratio = 287.0597 / 461.5250  # of the gas constants of dry air and vapour
    q = ratio * vapour / (pressure - (1 - ratio) * vapour)
    return q.assign_attrs(units="kg/kg") if isinstance(q, xr.DataArray) else q
