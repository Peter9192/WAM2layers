"""Functionality related to (non-standard) calendars."""

import re
import warnings
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import cftime
import xarray as xr

if TYPE_CHECKING:
    from wam2layers.config import Config

# Define a type alias for easier reuse
CfDateTime = (
    cftime.DatetimeNoLeap
    | cftime.Datetime360Day
    | cftime.DatetimeAllLeap
    | cftime.DatetimeGregorian
    | cftime.DatetimeJulian
    | cftime.DatetimeProlepticGregorian
)

CALENDAR_TYPES = Literal[
    "standard",
    "gregorian",
    "proleptic_gregorian",
    "noleap",
    "365_day",
    "360_day",
    "julian",
    "all_leap",
    "366_day",
]


def has_cftime(ds: xr.Dataset) -> bool:
    """Check if the dataset has dimension 'time' with cftime values."""
    return "cftime" in str(type(ds["time"].values[0]))


def get_calendar_type(ds: xr.Dataset) -> str:
    """Look up the calendar type using cftime."""
    if has_cftime(ds):
        return ds["time"].values[0].calendar
    else:
        return "standard"


def validate_calendar_type(config: "Config") -> None:
    file = template_to_files(config, var="ua")[0]
    data_calendar = get_calendar_type(xr.open_dataset(file))
    if data_calendar != config.calendar:
        msg = (
            "Calendar mismatch detected:\n"
            f"    The configuration file has calendar type '{config.calendar}', "
            f"while the data has calendar '{data_calendar}'.\n"
            "    This can lead to unpredictable errors!"
        )
        warnings.warn(msg)


def template_to_files(config: "Config", var: str) -> list[Path]:
    template = Path(config.filename_template.format(variable=var))
    return list(template.parent.glob(template.name))


def fix_deprecated_frequency(freq: str) -> str:
    """Auto-correct deprecated pandas frequencies for backward compatibility.

    Pandas some time ago deprecated some frequencies:

    > Deprecated since version 2.2.0: Aliases H, BH, CBH, T, S, L, U, and N are
    > deprecated in favour of the aliases h, bh, cbh, min, s, ms, us, and ns.

    This fix recognizes the old format and converts it to the new one.
    """
    deprecated_map = {
        r"(?i)^(\d*)CBH$": r"\1cbh",
        r"(?i)^(\d*)BH$": r"\1bh",
        r"(?i)^(\d*)H$": r"\1h",
        r"(?i)^(\d*)T$": r"\1min",
        r"(?i)^(\d*)S$": r"\1s",
        r"(?i)^(\d*)L$": r"\1ms",
        r"(?i)^(\d*)U$": r"\1us",
        r"(?i)^(\d*)N$": r"\1ns",
    }

    for pattern, repl in deprecated_map.items():
        if re.fullmatch(pattern, freq):
            return re.sub(pattern, repl, freq)
    return freq


def round_cftime(
    date: CfDateTime, freq: str, how: Literal["nearest", "floor", "ceil"]
) -> CfDateTime:
    """Round a CF datetime index to a nearest frequency."""
    if how == "nearest":
        return xr.CFTimeIndex([date], calendar=date.calendar).round(freq)[0]
    if how == "ceil":
        return xr.CFTimeIndex([date], calendar=date.calendar).ceil(freq)[0]
    if how == "floor":
        return xr.CFTimeIndex([date], calendar=date.calendar).floor(freq)[0]


def cftime_from_iso(timestamp: str, calendar: str) -> CfDateTime:
    """Return the time in a text such as 2021-07-01 or 2021-07-01T12:30."""
    return xr.date_range(timestamp, periods=1, calendar=calendar, use_cftime=True)[0]


def as_cftime(time: str | CfDateTime, calendar: str) -> CfDateTime:
    """Return the time in some calendar, from a text or from a time in a similar calendar."""
    text = time if isinstance(time, str) else time.isoformat()
    return cftime_from_iso(text, calendar)


def cut_period(
    start: CfDateTime, end: CfDateTime, frequency: str
) -> list[tuple[CfDateTime, CfDateTime]]:
    """Return the parts of a period, that is cut at whole days, hours, et cetera.

    From 22:30 to 2:00 with a frequency of 1D, it is cut at midnight.
    """
    if start > end:
        raise ValueError(f"The end ({end}) should be later than the start ({start})")
    first = round_cftime(start, frequency, "floor")
    times = xr.date_range(first, end, freq=frequency, use_cftime=True)
    return list(pairwise([start, *[t for t in times if start < t < end], end]))
