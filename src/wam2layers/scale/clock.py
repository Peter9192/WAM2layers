"""Time as whole seconds since 1850, in the calendar of the data.

The model only adds and compares times, and whole seconds do that exactly and in every
calendar (also with 360 days in a year). cftime is only used to read and print dates.
"""

import re

import cftime

EPOCH = "seconds since 1850-01-01 00:00:00"
UNITS = {"s": 1, "min": 60, "h": 3600, "d": 86400}


def seconds(text: str, calendar: str) -> int:
    """'2021-07-14T06:00' -> seconds since 1850."""
    text = text if "T" in text else f"{text}T00:00"
    form = "%Y-%m-%dT%H:%M" if text.count(":") == 1 else "%Y-%m-%dT%H:%M:%S"
    return from_cftime(cftime.datetime.strptime(text, form, calendar))


def from_cftime(date) -> int:
    return round(cftime.date2num(date, EPOCH, date.calendar))


def to_cftime(time: int, calendar: str):
    return cftime.num2date(time, EPOCH, calendar)


def text(time: int, calendar: str) -> str:
    return to_cftime(time, calendar).strftime("%Y-%m-%dT%H:%M")


def length(frequency: str) -> int:
    """'6h' or '1D' -> seconds."""
    number, unit = re.fullmatch(r"(\d*)\s*([a-z]+)", frequency.lower()).groups()
    return int(number or 1) * UNITS[unit]
