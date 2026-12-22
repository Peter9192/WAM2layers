"""Interpolate in time, while keeping only a few fields in memory."""

from bisect import bisect_left
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Literal

import numpy as np
import pandas as pd


class Between:
    """Fields at any moment between the first and the last time.

        wind = Between(times, load)
        wind(t)

    Only the fields around the last requested moment are in memory. This works both forward and
    backward in time. The best use is a loop that goes steadily in one direction.

    The result is meant for reading: numpy arrays in it can't be modified, because the same
    array can be needed again for the next moment. Use a copy if you want to change it.

    Args:
        times: the times for which there is a field, in increasing order. Can be numbers, or
            dates of any kind: numpy, pandas, datetime or cftime.
        load: function that returns the field at one of these times: a numpy array, an xarray
            object, or a dictionary with several of these. It must read the data, and not
            return something lazy.
        ahead: how many fields to load in advance, in the background, while your model works with
            the current ones. Useful if loading is slow. By default there is no background
            thread, because not everything can be used in two threads at the same time. Most
            versions of xarray and netCDF4 crash if you write a file while this reads another.
        method: "linear" to interpolate; "previous" or "next" to take the field before or after
            the requested moment, for example for totals over the period between two times.
    """

    def __init__(
        self,
        times: Sequence,
        load: Callable[[Any], Any],
        ahead: int = 0,
        method: Literal["linear", "previous", "next"] = "linear",
    ):
        if np.asarray(times).dtype.kind == "M":
            times = pd.DatetimeIndex(times)
        self.times = list(times)
        if not self.times or any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError("There should be at least one time, and times should increase.")
        if method not in ("linear", "previous", "next"):
            raise ValueError(f"method should be linear, previous or next, not {method!r}.")
        self.method = method
        self.ahead = ahead
        self._load = load
        self._fields: dict[int, Future] = {}
        self._position = 0
        self._direction = 1
        self._pool = ThreadPoolExecutor(1, "betweentimes") if ahead else None

    def __call__(self, t) -> Any:
        """The field at moment t."""
        before, after = self._neighbours(t)
        if before > self._position:
            self._direction = 1
        elif before < self._position:
            self._direction = -1
        self._position = before

        needed = {before, after}
        if before != after and self.method != "linear":
            needed = {before if self.method == "previous" else after}
        edge = max(needed) if self._direction == 1 else min(needed)
        later = [edge + self._direction * (i + 1) for i in range(self.ahead)]
        later = [i for i in later if 0 <= i < len(self.times)]

        for i in set(self._fields) - needed - set(later):
            self._fields.pop(i).cancel()
        for i in [*needed, *later]:
            if i not in self._fields:
                self._fields[i] = self._start_loading(i)

        first, *second = (self._get(i) for i in sorted(needed))
        if not second:
            return first
        weight = (t - self.times[before]) / (self.times[after] - self.times[before])
        return _read_only(_interpolate(first, second[0], float(weight)))

    def close(self) -> None:
        """Forget all fields, and stop the background thread."""
        for field in self._fields.values():
            field.cancel()
        self._fields.clear()
        if self._pool:
            self._pool.shutdown()

    def __enter__(self) -> "Between":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def _neighbours(self, t) -> tuple[int, int]:
        if not self.times[0] <= t <= self.times[-1]:
            raise ValueError(f"{t} is not between {self.times[0]} and {self.times[-1]}.")
        after = bisect_left(self.times, t)
        return (after, after) if self.times[after] == t else (after - 1, after)

    def _start_loading(self, i: int) -> Future:
        def load():
            return _read_only(self._load(self.times[i]))

        if self._pool:
            return self._pool.submit(load)
        field = Future()
        field.set_result(load())
        return field

    def _get(self, i: int) -> Any:
        try:
            return self._fields[i].result()
        except Exception:
            del self._fields[i]  # so that another attempt is possible
            raise


def _interpolate(a, b, weight: float):
    if isinstance(a, dict):
        return {name: _interpolate(a[name], b[name], weight) for name in a}
    if hasattr(a, "data_vars"):  # an xarray dataset: much faster than a + weight * (b - a)
        return a.copy(data={k: _interpolate(v.values, b[k].values, weight) for k, v in a.items()})
    return a + weight * (b - a)


def _read_only(field):
    if isinstance(field, dict):
        return {name: _read_only(value) for name, value in field.items()}
    if hasattr(field, "data_vars"):
        for variable in field.values():
            _read_only(variable)
    else:
        array = getattr(field, "values", field)
        if isinstance(array, np.ndarray):
            array.flags.writeable = False
    return field
