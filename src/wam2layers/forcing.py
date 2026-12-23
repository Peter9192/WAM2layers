"""Forcing: a plain dataset with the water in layers, its fluxes, rain and evaporation.

    water                kg m-2       (time, layer, latitude, longitude)
    east, north          kg m-1 s-1   (time, layer, latitude, longitude)
    rain, evaporation    kg m-2 s-1   (time, latitude, longitude)

Layer 0 is at the ground; latitude goes from north to south. Rain and evaporation are
both positive: dew counts as rain. A rain or evaporation value is the mean over the
interval that ends at its time, so the first one is never used, and may be missing.
"""

import warnings
from glob import glob
from itertools import pairwise
from pathlib import Path

import numpy as np
import xarray as xr

G = 9.80665  # gravitational acceleration, m s-2
LAYERED = ("time", "layer", "latitude", "longitude")
FLAT = ("time", "latitude", "longitude")
VARIABLES = {  # name: (dimensions, unit, name in words)
    "water": (LAYERED, "kg m-2", "water in the layer"),
    "east": (LAYERED, "kg m-1 s-1", "eastward flux of water in the layer"),
    "north": (LAYERED, "kg m-1 s-1", "northward flux of water in the layer"),
    "rain": (FLAT, "kg m-2 s-1", "rain, snow and dew, in the interval before"),
    "evaporation": (FLAT, "kg m-2 s-1", "evaporation, in the interval before"),
}
VERSION_3 = {"water": "s", "east": "fx", "north": "fy"}  # with _lower and _upper
VERSION_3_FLAT = {"rain": "precip", "evaporation": "evap"}


def check(forcing):
    """Return the forcing with its dimensions in order, or say what is wrong with it."""
    if missing := [n for n in VARIABLES if n not in forcing]:
        raise ValueError(f"The forcing has no {', '.join(missing)}")
    for name, (dims, *_) in VARIABLES.items():
        if set(forcing[name].dims) != set(dims):
            raise ValueError(
                f"'{name}' has {forcing[name].dims}, but should have {dims}"
            )
    forcing = forcing[list(VARIABLES)].transpose(*LAYERED)
    lat, lon = forcing.latitude.values, forcing.longitude.values
    if (np.diff(lat) >= 0).any() or (np.diff(lon) <= 0).any():
        raise ValueError(
            "Latitude should go from north to south, and longitude from west to east"
        )
    seconds = intervals(forcing.time)
    if not len(seconds) or seconds.min() <= 0:
        raise ValueError("The forcing needs at least two times, in order")
    if seconds.max() > 1.01 * seconds.min():
        i = int(seconds.argmax())
        warnings.warn(
            f"The times of the forcing aren't evenly spaced: {seconds[i] / 3600:g} hours"
            f" after {forcing.time.values[i]}. Is a file missing?",
            stacklevel=3,
        )
    for name in VARIABLES:
        values = forcing[name].values
        if name in VERSION_3_FLAT:
            values = values[1:]
        if not np.isfinite(values).all():
            raise ValueError(f"'{name}' has missing values")
        if name not in ("east", "north") and values.min() < 0:
            raise ValueError(
                f"'{name}' has negative values, down to {values.min():.3g}"
            )
    return forcing


def intervals(time):
    """Seconds between the times, also for calendars without leap days."""
    steps = np.diff(time.values)
    if steps.dtype.kind == "m":
        return steps / np.timedelta64(1, "s")
    return np.array([step.total_seconds() for step in steps])


def described(forcing):
    for name, (_, units, words) in VARIABLES.items():
        forcing[name].attrs = dict(units=units, long_name=words)
    return forcing


def to_layers(atmosphere, layers=2):
    """Add up the water and its fluxes over the levels in each layer.

    layers: 2 gives the layers of version 3, with one border at 0.72878581 * ps +
    7438.803 Pa (about 800 hPa at sea level: often the winds differ most around it).
    Another number gives that many equal parts of the surface pressure, and a list has
    the borders as parts of the surface pressure, from the ground up. A level that
    crosses a border is split by pressure.
    """
    ps = atmosphere.ps
    if isinstance(layers, int) and layers == 2:
        borders = [0.72878581 * ps + 7438.803]
    elif isinstance(layers, int):
        borders = [ps * (1 - k / layers) for k in range(1, layers)]
    else:
        if (np.diff([1, *layers, 0]) >= 0).any():
            raise ValueError("The borders should go down from 1 (ground) to 0 (top)")
        borders = [ps * part for part in layers]
    borders = [ps, *borders, 0 * ps]
    found = {name: [] for name in ("water", "east", "north")}
    for low, high in pairwise(borders):
        thick = np.minimum(atmosphere.p_bottom, low) - np.maximum(
            atmosphere.p_top, high
        )
        water = atmosphere.q * thick.clip(0) / G
        for name, wind in (
            ("water", 1),
            ("east", atmosphere.u),
            ("north", atmosphere.v),
        ):
            found[name].append((water * wind).sum("level"))
    forcing = xr.Dataset(
        {name: xr.concat(fields, "layer") for name, fields in found.items()}
        | {name: atmosphere[name] for name in ("rain", "evaporation")},
        attrs=atmosphere.attrs | {"layers": str(layers)},
    )
    return described(forcing.drop_vars("level", errors="ignore").transpose(*LAYERED))


def open_forcing(data):
    """Forcing from a dataset, a file, or many: a list or a pattern such as "2021-*.nc".

    Files with one day each are joined. Also reads the files of version 3, with two
    layers. Their rain is that of the interval that ends at its time, too.
    """
    if not isinstance(data, xr.Dataset):
        if isinstance(data, (str, Path)):
            files = sorted(glob(str(data)))
        else:
            files = list(data)
        if not files:
            raise FileNotFoundError(f"No files for {data}")
        days = []
        for file in files:
            with xr.open_dataset(file) as day:
                bounds = [n for n in day if str(n).endswith("_bnds")]
                days.append(day.drop_vars(bounds).load())
        data = xr.concat(days, "time") if len(days) > 1 else days[0]
    if any(name in data for name in VERSION_3_FLAT.values()):
        two = {n: (f"{old}_lower", f"{old}_upper") for n, old in VERSION_3.items()}
        needed = [*sum(two.values(), ()), *VERSION_3_FLAT.values()]
        if missing := [n for n in needed if n not in data]:
            raise ValueError(f"The forcing has no {', '.join(missing)}")
        data = xr.Dataset(
            {n: xr.concat([data[x] for x in pair], "layer") for n, pair in two.items()}
            | {n: data[old] for n, old in VERSION_3_FLAT.items()},
            attrs=data.attrs,
        )
    return described(check(data))


def made_up(
    hours=24, latitude=(0.0,), longitude=range(10), water=20.0, east=0.0,
    north=0.0, rain=0.0, evaporation=0.0, every=1,
):  # fmt: skip
    """Weather from numbers, to try things out and for known answers.

    water in kg m-2 per layer, winds in m/s, rain and evaporation in kg m-2 s-1; a value
    `every` so many hours. A list gives a number for each layer, from the ground up; an
    array has the dimensions of the forcing, or its last ones.
    """

    def layered(x):
        x = np.asarray(x, float)
        return x[:, None, None] if x.ndim == 1 else x

    fields = [layered(x) for x in (water, east, north)]
    layers = max(x.shape[-3] if x.ndim > 2 else 1 for x in fields)
    size = len(np.atleast_1d(latitude)), len(longitude)
    times = hours // every + 1
    water, east, north = (np.broadcast_to(x, (times, layers, *size)) for x in fields)
    rain, evaporation = (
        np.broadcast_to(np.asarray(x, float), (times, *size))
        for x in (rain, evaporation)
    )
    time = np.datetime64("2000-01-01", "ns")
    time = time + np.arange(times) * np.timedelta64(every, "h")
    forcing = xr.Dataset(
        {
            "water": (LAYERED, water.copy()),
            "east": (LAYERED, water * east),
            "north": (LAYERED, water * north),
            "rain": (FLAT, rain.copy()),
            "evaporation": (FLAT, evaporation.copy()),
        },
        dict(time=time, latitude=np.atleast_1d(latitude), longitude=list(longitude)),
    )
    return described(forcing)
