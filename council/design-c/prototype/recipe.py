"""Prototype of the recipes: any files to weather on levels. No dataset is named in the code, only in recipes."""

from dataclasses import dataclass, field

import numpy as np
import xarray as xr

G = 9.80665


class DataError(ValueError):
    """The data can't be right; the message names the variable as the user calls it."""


# unit in the file -> (factor, unit here). Amounts (kg m-2 per interval) are divided by the interval.
UNITS = {
    "kg/kg": (1, "kg/kg"), "kgkg**-1": (1, "kg/kg"), "kgkg-1": (1, "kg/kg"), "1": (1, "kg/kg"), "g/kg": (1e-3, "kg/kg"),
    "Pa": (1, "Pa"), "hPa": (100, "Pa"), "millibars": (100, "Pa"),
    "m/s": (1, "m/s"), "ms**-1": (1, "m/s"), "ms-1": (1, "m/s"),
    "kgm-2s-1": (1, "kg m-2 s-1"), "mm/day": (1 / 86400, "kg m-2 s-1"), "W/m2": (1 / 2.45e6, "kg m-2 s-1"),
    "Wm-2": (1 / 2.45e6, "kg m-2 s-1"), "m": (1000, "kg m-2"), "mofwaterequivalent": (1000, "kg m-2"),
    "kgm-2": (1, "kg m-2"), "kgm**-2": (1, "kg m-2"),
}  # fmt: skip

# What is expected, and between which values the largest one must be, on any normal day.
EXPECTED = {
    "q": ("kg/kg", 5e-4, 0.05), "qs": ("kg/kg", 1e-4, 0.05), "ps": ("Pa", 5e4, 1.2e5), "level": ("Pa", 5e4, 1.2e5),
    "u": ("m/s", 1, 200), "v": ("m/s", 1, 200), "us": ("m/s", 0.1, 100), "vs": ("m/s", 0.1, 100),
    "total_water": ("kg m-2", 1, 120), "rain": ("kg m-2 s-1", 1e-6, 0.1), "evaporation": ("kg m-2 s-1", 1e-6, 1e-3),
}  # fmt: skip


@dataclass
class Recipe:
    """Which variable is what: a name in the files, or a function of the dataset."""

    q: object
    u: object
    v: object
    rain: object
    evaporation: object
    surface_pressure: object
    surface: dict = field(default_factory=dict)  # q, u, v near the ground, for pressure levels
    total_water: object = None
    edges: object = None  # (level coordinate, ps) -> p_top, p_bottom; None if the levels are always pressures
    prepare: object = None  # dataset -> dataset, for what a list of names can't say


def find(data, *options):
    """The name of a coordinate, by the names that are common for it."""
    for name in options:
        if name in data.coords:
            return name
    raise DataError(f"No coordinate for {options[0]}; the data has {list(data.coords)}")


def pick(files, source):
    """A variable, or what a function makes of the first dataset."""
    if callable(source):
        return source(files[0])
    for data in files:
        if source in data:
            return data[source]
    raise DataError(f"'{source}' isn't in the data, which has {[n for d in files for n in d.data_vars]}")


def read(files, source, meaning, hours):
    """One variable, in our units; checks the unit and the size, and names the user's variable."""
    values = pick(files, source)
    name = source if isinstance(source, str) else (values.name or f"{meaning} (calculated)")
    wanted, low, high = EXPECTED[meaning]
    unit = values.attrs.get("units", "").replace(" ", "").replace("^", "**")
    if unit not in UNITS:
        raise DataError(f"'{name}': unit '{unit}' isn't known; expected something like {wanted}")
    factor, found = UNITS[unit]
    if found == "kg m-2" and wanted == "kg m-2 s-1":  # an amount per interval
        factor, found = factor / (hours * 3600), wanted
    if found != wanted:
        raise DataError(f"'{name}' is in {unit}, but {meaning} should be in {wanted}")
    values = values * factor
    largest = float(abs(values).max())
    if np.isnan(values).any() or not low <= largest <= high:
        raise DataError(f"'{name}': largest value {largest:.3g} {wanted} in {unit}; expected {low:g} to {high:g}")
    if meaning not in ("u", "v", "us", "vs", "evaporation") and values.min() < -0.01 * largest:
        raise DataError(f"'{name}': has negative values, down to {float(values.min()):.3g} {wanted}")
    if meaning == "evaporation" and values.mean() < 0:
        raise DataError(f"'{name}': evaporation is negative on average; is upward the negative direction?")
    return values


def conventions(data):
    """Our names for the coordinates, longitude from -180 to 180, and latitude from north to south."""
    names = {"latitude": ("latitude", "lat"), "longitude": ("longitude", "lon")}
    data = data.rename({n: k for k, v in names.items() if (n := find(data, *v)) != k})
    data = data.rename({n: "level" for n in ("plev", "lev") if n in data.coords})
    data = data.assign_coords(longitude=(data.longitude + 180) % 360 - 180)
    return data.sortby("longitude").sortby("latitude", ascending=False)


def over_intervals(rate, times):
    """Mean fluxes over the intervals between the times of the weather, whatever the length of their own.

    CMIP labels a mean with the middle of its interval, ERA5 with the end. Bounds would say it; without them, a
    label that isn't a weather time is taken as the middle.
    """
    t = rate["time"].values
    if len(t) == len(times) and (t == times).all():
        return rate
    if np.isin(t, times).any():
        raise DataError(f"'{rate.name}' has other times than the wind, and no bounds: middle or end of the interval?")
    parts = [rate.isel(time=(t > a) & (t < b)).mean("time") for a, b in zip(times, times[1:])]
    if any(p.isnull().any() for p in parts):
        raise DataError(f"'{rate.name}' doesn't cover every interval")
    return xr.concat([parts[0] * np.nan, *parts], "time").assign_coords(time=times)


def open_weather(data, recipe):
    """Weather on levels: q, u, v, p_top, p_bottom [time, level, M, N] and rain, evaporation [time, M, N]."""
    files = [data] if isinstance(data, xr.Dataset) else list(data)  # a list, if they have different times
    files = [conventions(recipe.prepare(d) if recipe.prepare else d) for d in files]
    times = pick(files, recipe.q)["time"].values
    hours = (times[1] - times[0]) / np.timedelta64(1, "h") if times.dtype.kind == "M" else (times[1] - times[0]).total_seconds() / 3600
    get = lambda source, meaning: read(files, source, meaning, hours)  # noqa: E731
    vapour = get(recipe.evaporation, "evaporation")
    # Dew counts as rain. Split it off before taking means: afterwards it has cancelled against evaporation.
    evaporation, dew = (over_intervals(v.rename(vapour.name), times) for v in (vapour.clip(0), -vapour.clip(max=0)))
    rain = over_intervals(get(recipe.rain, "rain"), times)
    ps = get(recipe.surface_pressure, "ps")
    air = xr.Dataset({n: get(getattr(recipe, n), n) for n in "quv"})
    unit = air["level"].attrs.get("units", "")
    if unit in ("Pa", "hPa", "millibars"):
        air = around_pressures(air.assign_coords(level=air.level * UNITS[unit][0]), ps, {n: get(recipe.surface[n], n + "s") for n in "quv"})
    elif recipe.edges:
        top, bottom = recipe.edges(air.level, ps)
        air = air.assign(p_top=top, p_bottom=bottom)
    else:
        raise DataError(f"The levels are in '{unit}', not a pressure; the recipe needs `edges` for them")
    if recipe.total_water and any(recipe.total_water in f for f in files):  # not everybody has it
        column = (air.q * (air.p_bottom - air.p_top)).sum("level") / G
        air["q"] = air.q * get(recipe.total_water, "total_water") / column
    out = air.assign(ps=ps, rain=rain.clip(0) + dew, evaporation=evaporation)
    return out.transpose("time", "level", "latitude", "longitude").assign_attrs(hours=hours)


def around_pressures(air, ps, surface):
    """The air that each pressure level stands for: halfway to its neighbours. The air near the ground is a level too."""
    air = air.sortby("level")
    p = air.level
    below = np.minimum(p.shift(level=-1).fillna(np.inf), ps)
    bottom = (p + below) / 2
    top = bottom.shift(level=1).fillna(p[0] / 2)
    above = p < ps
    low = xr.Dataset(surface)
    low = low.assign(p_top=bottom.where(above).max("level"), p_bottom=ps).expand_dims(level=[np.inf])
    return xr.concat([air.assign(p_top=top.where(above, ps), p_bottom=bottom.where(above, ps)), low], "level", coords="minimal")


def to_layers(weather, edges):
    """What Layers(...) does first: levels to layers; edges are parts of the surface pressure, from 1 to 0."""
    out = {"water": [], "fx": [], "fy": []}
    edges = [e(weather.ps) if callable(e) else e * weather.ps for e in edges]
    for low, high in zip(edges, edges[1:]):
        part = np.minimum(weather.p_bottom, low) - np.maximum(weather.p_top, high)
        water = weather.q * part.clip(0) / G
        for name, wind in (("water", 1), ("fx", weather.u), ("fy", weather.v)):
            out[name].append((water * wind).sum("level").values)
    layers = {k: np.stack(v, 1) for k, v in out.items()}
    return layers | dict(rain=weather.rain.values, evaporation=weather.evaporation.values,
                         grid=weather.ps.to_dataset(name="ps"), hours=weather.hours)  # fmt: skip


def humidity(dewpoint, pressure):
    """Specific humidity (kg/kg) from the dew point (K) and the pressure (Pa)."""
    e = 611.21 * np.exp(17.502 * (dewpoint - 273.15) / (dewpoint - 32.19))
    r = 287.0597 / 461.5250
    return (r * e / (pressure - (1 - r) * e)).assign_attrs(units="kg/kg")


def era5_edges(level, ps):
    """Pressure at the top and the bottom of (some of) the 137 model levels of ERA5. Borrowed from base."""
    import weather  # noqa: F401 (makes base importable)
    from wam2layers.atmosphere.era5 import get_edges

    a, b = get_edges([int(n) for n in level.values])
    p = [xr.DataArray(x, dims="level", coords={"level": level}) + xr.DataArray(y, dims="level", coords={"level": level}) * ps
         for x, y in ((a[:-1], b[:-1]), (a[1:], b[1:]))]  # fmt: skip
    return p


era5 = Recipe(q="q", u="u", v="v", rain="tp", surface_pressure="sp", total_water="tcw", edges=era5_edges,
              evaporation=lambda d: (-d.e).assign_attrs(units="m"),
              surface=dict(q=lambda d: humidity(d.d2m, d.sp), u="u10", v="v10"))  # fmt: skip
cmip6 = Recipe(q="hus", u="ua", v="va", rain="pr", surface_pressure="ps", evaporation="hfls",
               surface=dict(q="huss", u="uas", v="vas"))  # fmt: skip
