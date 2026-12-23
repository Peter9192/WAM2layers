"""Checks of data and settings. Each message says what is wrong and what to do.

Two kinds of problems: without some things we can't calculate, those always give an error.
Other things are only unlikely. They give a warning, or an error that you can overrule with
check=False.
"""

import difflib
import warnings

import numpy as np

from wam2layers.grid import cell_area, cell_sides

NEEDED = {
    "s_upper": ("water in the upper layer", "kg m-2"),
    "s_lower": ("water in the lower layer", "kg m-2"),
    "fx_upper": ("eastward water flux in the upper layer", "kg m-1 s-1"),
    "fy_upper": ("northward water flux in the upper layer", "kg m-1 s-1"),
    "fx_lower": ("eastward water flux in the lower layer", "kg m-1 s-1"),
    "fy_lower": ("northward water flux in the lower layer", "kg m-1 s-1"),
    "precip": ("precipitation", "kg m-2 s-1"),
    "evap": ("evaporation, positive upward", "kg m-2 s-1"),
}
# Largest value that can happen on the grid of a weather model, with a wide margin
LARGEST = {
    "s_upper": 100, "s_lower": 100, "precip": 0.1, "evap": 0.0007,
    "fx_upper": 5000, "fy_upper": 5000, "fx_lower": 5000, "fy_lower": 5000,
}  # fmt: skip
SAME_UNITS = {
    "kg m-2": {"kg m-2", "kg m**-2", "kg/m2", "kg/m^2", "mm"},
    "kg m-1 s-1": {"kg m-1 s-1", "kg m**-1 s**-1", "kg/m/s"},
    "kg m-2 s-1": {"kg m-2 s-1", "kg m**-2 s**-1", "kg/m2/s", "kg/m^2/s", "mm/s", "mm s-1"},
}
OVERRULE = "If you are sure that the data is right, use check=False."


class DataError(ValueError):
    """The input data can't be right."""


def warn(message):
    warnings.warn(message, UserWarning, stacklevel=4)


def check_data(data, check=True, enough_times=True):
    """Check the input, and put latitude from north to south."""
    data = standard_names(data)
    missing = [name for name in NEEDED if name not in data]
    if missing:
        lines = []
        for name in missing:
            others = [str(other) for other in data.data_vars if other not in NEEDED]
            similar = [other for other in others if other.startswith(name)]
            similar += difflib.get_close_matches(name, others, 1, 0.6)
            hint = f" Did you mean '{similar[0]}'? Rename it." if similar else ""
            lines.append(f"  {name}: {NEEDED[name][0]} ({NEEDED[name][1]}).{hint}")
        raise DataError(
            "The data misses:\n" + "\n".join(lines) + f"\nIt has: {', '.join(data.data_vars)}.\n"
            "If you have wind and humidity on levels, first use two_layers() or prepare_era5()."
        )
    for name in ("time", "latitude", "longitude"):
        least = 1 if name == "time" and not enough_times else 3
        if name not in data.dims or data.sizes[name] < least:
            raise DataError(
                f"The data needs a dimension '{name}' with at least {least} values. "
                f"It has {dict(data.sizes)}. Rename or select differently."
            )
        steps = np.diff(data[name].values)
        if not len(steps):
            continue
        if name != "time":
            if data.indexes[name].is_monotonic_decreasing and name == "longitude":
                raise DataError("Longitude should increase: use data.sortby('longitude').")
            if not np.allclose(steps, steps[0], rtol=1e-2):
                raise DataError(
                    f"The steps in {name} aren't equal ({np.abs(steps).min():g} to "
                    f"{np.abs(steps).max():g} degrees). The model needs a regular grid. Sort the "
                    "data, or interpolate it to a regular grid first."
                )
        elif not (steps > steps[0] * 0).all():
            raise DataError(
                "The times in the data aren't in order, or occur twice. Use "
                "data.sortby('time').drop_duplicates('time')."
            )
        elif steps.max() > steps.min():
            gap = int(np.argmax(steps))
            raise DataError(
                f"There is a gap in the data after {data.indexes['time'][gap]}. "
                "Add the missing times, or select the part before or after the gap."
            )
    if data.latitude.values[0] < data.latitude.values[-1]:
        data = data.isel(latitude=slice(None, None, -1))  # harmless, so no need to complain
    if check:
        _check_values(data)
    return data


def standard_names(data):
    """Accept common other names for the dimensions."""
    names = {
        "lat": "latitude",
        "lon": "longitude",
        "valid_time": "time",
        "model_level": "level",
        "pressure_level": "level",
        "lev": "level",
        "plev": "level",
    }
    return data.rename({a: b for a, b in names.items() if a in data.dims and b not in data.dims})


def _check_values(data):
    for name, (what, units) in NEEDED.items():
        given = data[name].attrs.get("units")
        if given and " ".join(given.split()) not in SAME_UNITS[units]:
            raise DataError(
                f"The units of {name} are '{given}', but the model needs {units}"
                f"{' (the same as mm per second)' if units.endswith('m-2 s-1') else ''}. "
                f"Convert the values, and set data['{name}'].attrs['units'] = '{units}'. {OVERRULE}"
            )
    # A few moments are enough to see that something is wrong
    moments = np.unique(np.linspace(0, data.sizes["time"] - 1, 8).astype(int))
    sample = data[list(NEEDED)].isel(time=moments).load(scheduler="synchronous")
    for name, (what, units) in NEEDED.items():
        values = sample[name].values
        if np.isnan(values).any():
            raise DataError(
                f"{name} has missing values (NaN) in {np.isnan(values).mean():.1%} of the cells. "
                "Select a part without them, or fill them, for example with "
                "data.fillna(0) if that makes sense."
            )
        low, high = float(values.min()), float(values.max())
        if name == "evap" and -low > high:
            raise DataError(
                f"Evaporation is mostly negative (lowest value {low:.2g}). The model wants it "
                f"positive upward: use data['evap'] = -data['evap']. {OVERRULE}"
            )
        if name[0] != "f" and low < -1e-6 * max(high, 1):
            raise DataError(
                f"{name} has negative values (lowest {low:.2g}). Dew (negative evaporation) "
                f"counts as precipitation: data['precip'] = data.precip - data.evap.clip(max=0), "
                f"and then data['evap'] = data.evap.clip(min=0). {OVERRULE}"
            )
        if max(abs(low), high) > LARGEST[name]:
            hint = " Is it in mm per hour, or metres?" if units.endswith("m-2 s-1") else ""
            raise DataError(
                f"The largest value of {name} ({what}) is {max(abs(low), high):.3g}, "
                f"which is too much for {units}.{hint} {OVERRULE}"
            )
        if name[0] == "s" and high < 0.5:
            raise DataError(
                f"There is hardly any water in {name}: at most {high:.2g} {units}. "
                f"Are the units right? {OVERRULE}"
            )
    _check_balance(data)


def _check_balance(data):
    """Does the water that moves explain the rain? A quick test of units, signs and directions.

    In every column, precipitation - evaporation = inflow - increase of the water. That never fits
    exactly, but the best fit over many cells should be close to 1 x rain - 1 x evaporation.
    In the data that we tried it was 0.6 to 1.2 for rain and 0.7 to 1.1 for evaporation.
    """
    cells = data.sizes["latitude"] * data.sizes["longitude"]
    n = int(np.clip(1e6 // cells, 4, min(48, data.sizes["time"])))
    start = (data.sizes["time"] - n) // 2
    part = data[list(NEEDED)].isel(time=slice(start, start + n)).load(scheduler="synchronous")
    if (n - 1) * cells < 35_000:
        return  # too small to say anything
    if not all(np.isfinite(part[name].values).all() for name in NEEDED):
        return  # missing values are reported when we get there
    part = part.transpose("time", "latitude", "longitude").astype("float64")
    dy, dx = cell_sides(data)
    seconds = (part.indexes["time"] - part.indexes["time"][0]).total_seconds().values

    water = (part.s_upper + part.s_lower).values
    east = np.gradient((part.fx_upper + part.fx_lower).values * dy, axis=2)
    north = np.gradient((part.fy_upper + part.fy_lower).values * dx[:, None], axis=1)
    inflow = (north - east) / cell_area(data)[:, None]

    def halfway(field):
        return (field[1:] + field[:-1])[:, 1:-1, 1:-1] / 2

    increase = np.diff(water, axis=0) / np.diff(seconds)[:, None, None]
    observed = halfway(inflow) - increase[:, 1:-1, 1:-1]
    rain, evap = halfway(part.precip.values), halfway(part.evap.values)
    terms = np.stack([rain.mean(axis=0).ravel(), -evap.mean(axis=0).ravel()], axis=1)
    if (terms.std(axis=0) == 0).any():
        return
    fit = np.linalg.lstsq(terms, observed.mean(axis=0).ravel(), rcond=None)[0]
    if (fit < 0.33).any() or (fit > 2.5).any():
        warn(
            "The water balance of the data doesn't fit. The wind and the amount of water "
            f"suggest {fit[0]:.2g} times this precipitation and {fit[1]:.2g} times this "
            "evaporation. Both should be about 1. About 0.28 or 0.001 means wrong units (they "
            "should be kg m-2 s-1, the same as mm per second). Negative or random numbers can mean "
            "that the data is upside down, or that a flux has the wrong sign."
        )


def check_event(start, end, clock):
    if start < 0 or start >= clock.last or end - clock.last > clock.interval:
        raise ValueError(
            f"The event ({clock.label(start)} to {clock.label(end)}) isn't inside the data, "
            f"which has {clock.times[0]} to {clock.times[-1]}. Choose another event, "
            "or get more data."
        )


def check_lead(first, last, start, end, lead, backward):
    days = (start - first if backward else last - end) / 86400
    if lead is None and days < 5:
        warn(
            f"There are only {days:.1f} days of data {'before' if backward else 'after'} the "
            "event. Water stays in the air for more than a week, so a large part will still be "
            "in the air at the end. 10 to 15 days is better."
        )


def check_region(mask, periodic):
    inside = mask.values > 0
    south_north = inside[[0, -1]].any()
    if south_north or (inside[:, [0, -1]].any() and not periodic):
        warn(
            "The region touches the edge of the data, where water leaves the domain at once. "
            "Use data for a larger area."
        )


def check_result(limited, dt):
    if limited > 0.02:
        warn(
            f"The time step of {dt:g} s is too long: in {limited:.0%} of the cells the wind had "
            "to be reduced to keep the model stable, so the water moves too slowly. Leave out "
            "timestep to let the model choose, or use a shorter one."
        )
