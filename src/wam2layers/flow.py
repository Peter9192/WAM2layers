"""Follow tagged water through the weather: from a forcing dataset to an output dataset."""

import hashlib
import inspect
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import xarray as xr

from . import moves as numpy_engine
from .forcing import check, intervals
from .moves import make_moves

# One earth for winds and areas. (Version 3 had 0.1% less for the winds.)
RADIUS = 6.371e6  # m
METRES = np.deg2rad(1) * RADIUS  # per degree of latitude
MOST_PARTS = 16  # an interval is split in at most this many times more steps

PLACES = {  # name: what it means backward; what it means forward
    "tagged": ("tagged rain", "tagged evaporation"),
    "found": ("evaporation that became tagged rain", "rain from tagged evaporation"),
    "edge": ("came in through the sides", "left through the sides"),
    "appeared": ("appears in the data without a reason", "always 0"),
    "vanished": ("tag left behind by water that vanished", "always 0"),
    "in_air": ("in the air at the start", "in the air at the end"),
}


class Flow:
    """The moves of all water in some weather, worked out when they are needed.

    Arguments:
        forcing: the weather in layers; see forcing.py
        mixing: draughts between the layers, as a multiple of the exchange that the data
            show, or a function (water, net, seconds) -> kg. 3 is a habit, no more
        longest_step: in seconds. An interval of the data is cut in steps of at most this,
            and in shorter ones until no wind asks more than a cell can give
        keep: keep the moves in memory, for many questions about a small area
    """

    def __init__(self, forcing, mixing=3, longest_step=600, keep=False):
        self.forcing = check(forcing)
        self.mixing, self.longest_step, self.keep = mixing, longest_step, keep
        self.settings = dict(mixing=written_down(mixing), longest_step=longest_step)
        self.seconds = intervals(self.forcing.time)
        self.steps, self.held_back, self._kept, self._rest = {}, {}, {}, {}

        lat, lon = (
            self.forcing[n].values.astype(float) for n in ("latitude", "longitude")
        )
        dlon = np.diff(lon).mean() if len(lon) > 1 else None
        dlat = -np.diff(lat) if len(lat) > 1 else np.array([dlon])  # square cells
        dlon = dlat.mean() if dlon is None else dlon
        if len(lon) > 1 and abs(np.diff(lon) - dlon).max() > 0.01 * dlon:
            raise ValueError("Longitudes should be evenly spaced")
        middle = (lat[1:] + lat[:-1]) / 2
        sides = np.block([lat[0] + dlat[0] / 2, middle, lat[-1] - dlat[-1] / 2])
        sides = np.deg2rad(sides.clip(-90, 90))  # from north to south
        self.wraps = bool(abs(len(lon) * dlon - 360) < dlon / 2)
        self.area = -np.diff(np.sin(sides))[:, None] * RADIUS**2 * np.deg2rad(dlon)
        self._east_side = -np.diff(sides)[:, None] * RADIUS  # m, for each row
        self._south_side = (
            dlon * METRES * np.cos(sides)[:, None]
        )  # north sides, and last

    def _at(self, i):
        """Water in kg, and kg/s through the sides to the east and south, at time i.

        The flux through a side is the mean of the two cells next to it. The outer sides
        have the flux of the last cell.
        """
        water, east, north = (
            self.forcing[n].values[i].astype(float) for n in ("water", "east", "north")
        )
        if self.wraps:
            east = np.concatenate([east[..., -1:], east, east[..., :1]], -1)
        else:
            east = np.pad(east, [(0, 0), (0, 0), (1, 1)], mode="edge")
        north = np.pad(north, [(0, 0), (1, 1), (0, 0)], mode="edge")
        east = (east[..., 1:] + east[..., :-1]) / 2 * self._east_side
        south = -(north[:, 1:] + north[:, :-1]) / 2 * self._south_side
        return water * self.area, east, south

    def moves(self, i):
        """The moves of each step between the times i and i + 1, in the order of time.

        Water changes linearly from one time to the next; the wind is that of the middle
        of the step. Rain and evaporation are the mean of the interval, all the time.
        """
        if i in self._kept:
            return self._kept[i]
        (w0, *wind0), (w1, *wind1) = self._at(i), self._at(i + 1)
        rain, evaporation = (
            self.forcing[n].values[i + 1].astype(float) * self.area
            for n in ("rain", "evaporation")
        )
        first = parts = int(np.ceil(self.seconds[i] / self.longest_step))
        while True:
            dt, last = self.seconds[i] / parts, parts >= MOST_PARTS * first
            steps = []
            for j in range(parts):
                start, middle, stop = j / parts, (j + 0.5) / parts, (j + 1) / parts
                before, after = (w0 + (w1 - w0) * x for x in (start, stop))
                winds = (dt * (a + (b - a) * middle) for a, b in zip(wind0, wind1))
                fall, rise = rain * dt, evaporation * dt
                try:
                    step = make_moves(
                        before, after, *winds, fall, rise, self.mixing, dt, self.wraps
                    )
                except ValueError as error:
                    if last:
                        when = self.forcing.time.values[i + 1]
                        raise ValueError(
                            f"{error}, in the interval to {when}"
                        ) from None
                    break
                steps.append(step)
                if step.held_back and not last:
                    break
            else:
                break
            parts *= 2
        self.steps[i], self.held_back[i] = parts, max(s.held_back for s in steps)
        rest = sum((s.appeared - s.vanished).sum(0) for s in steps)
        self._rest[i] = rest.astype("float32")
        if self.keep:
            self._kept[i] = steps
        return steps

    def unexplained_weather(self, hours=12):
        """Water of whole columns that comes or goes without a reason, as part of all.

        Added up over some hours, because errors that cancel do no harm; the worst period
        counts. An alarm for bad input: on three days of ERA5 it is 5 to 12%, and with a
        reversed wind 20 to 116%. It misses smaller errors, such as half the wind.
        """
        n = len(self.seconds)
        for i in set(range(n)) - set(self._rest):
            self.moves(i)
        size = min(n, max(1, round(hours * 3600 / self.seconds.min())))
        worst = 0.0
        for k in {*range(0, n - size + 1, size), n - size}:
            rest = abs(sum(self._rest[i] for i in range(k, k + size))).sum()
            worst = max(worst, float(rest / self._at(k)[0].sum()))
        return worst

    def track(self, rain=None, evaporation=None, air=None, every=None, engine=None):
        """Follow tagged rain back to its origin, or tagged evaporation to its fate.

        Arguments:
            rain or evaporation: the tag, 0 to 1: which part to follow. A number or an
                array with any of time, latitude and longitude, and one more dimension if
                there are more tags; a dict of such tags also works. It multiplies the
                rain with the same time, so that of the interval before.
            air: tagged water in kg m-2 that is in the air already, at the start (forward)
                or the end (backward): `in_air` of another run in the same direction. It
                counts as tagged.
            every: such as "1D": add up over these periods, instead of over all time
            engine: a module with other versions of moves.forward and moves.backward

        Returns:
            a dataset with, in kg m-2, tagged, and where it went: found + edge + in_air +
            appeared - vanished = tagged
        """
        if rain is not None and evaporation is not None:
            raise ValueError("Tag rain (goes back) or evaporation (forward), not both")
        if rain is None and evaporation is None and air is None:
            raise ValueError("Nothing is tagged: give rain, evaporation or air")
        back, engine = rain is not None, engine or numpy_engine
        tag, one = tagged(rain if back else evaporation, self.forcing.rain, most=1)
        air, more = tagged(air, self.forcing.water.isel(time=0, drop=True))
        if one is not None and more is not None and not one.equals(more):
            raise ValueError("The tag and the air should have the same tags")
        extra = one if one is not None else more
        many = 1 if extra is None else len(extra)

        n, area, time = len(self.seconds), self.area[..., None], self.forcing.time
        end = 0 if back else n  # the run ends here, and starts at the other side
        air = np.array(np.broadcast_to(air, (*air.shape[:-1], many))) * area
        state = air
        if back:
            water = self._at(n)[0][..., None]
            state = np.divide(air, water, out=np.zeros_like(air), where=water > 0)
        period, labels = periods(time, every)
        shape = (len(labels), *tag.shape[1:-1], many)
        books = {name: np.zeros(shape) for name in PLACES if name != "in_air"}
        for i in reversed(range(n)) if back else range(n):
            now = {name: book[period[i]] for name, book in books.items()}
            here = np.array(np.broadcast_to(tag[i + 1], shape[1:]))
            steps = self.moves(i)
            for step in reversed(steps) if back else steps:
                follow = engine.backward if back else engine.forward
                state = follow(step, state, here, now)
        books["tagged"][-1 if back else 0] += air.sum(0)
        books["in_air"] = state * self._at(end)[0][..., None] if back else state

        grid = ("latitude", "longitude", "tag" if extra is None else extra.name)
        output = xr.Dataset(coords={n: self.forcing[n] for n in grid[:2]})
        for name, words in PLACES.items():
            dims = ("layer" if name == "in_air" else "time", *grid)
            about = dict(units="kg m-2", long_name=name.replace("_", " "))
            about["description"] = "Tagged water: " + words[0 if back else 1]
            output[name] = (dims, books[name] / area, about)
        about = dict(units="m2", long_name="area of the cell")
        whole = self.area * np.ones(output.sizes["longitude"])
        output = output.assign_coords(area=(grid[:2], whole, about))
        output = output.squeeze("tag") if extra is None else output.assign_coords(
            {extra.name: extra}
        )  # fmt: skip
        output = output.assign_coords(time=labels) if every else output.squeeze("time")
        output.attrs = self.forcing.attrs | self.settings | {
            "title": "Tagged water, followed by WAM2layers",
            "direction": "backward" if back else "forward",
            "first_time": str(time.values[0]), "last_time": str(time.values[-1]),
            "every": every or "all", "engine": engine.__name__.split(".")[-1],
            "steps": sum(self.steps.values()), "held_back": max(self.held_back.values()),
            "unexplained_weather": self.unexplained_weather(),
            "version": version("wam2layers"), "code": code(),
        }  # fmt: skip
        warn_about(output)
        return output


def track(
    forcing, rain=None, evaporation=None, air=None, mixing=3, longest_step=600,
    every=None, engine=None,
):  # fmt: skip
    """Follow tagged water, for one question; see Flow and Flow.track."""
    flow = Flow(forcing, mixing, longest_step)
    return flow.track(rain, evaporation, air, every, engine)


def budget(output):
    """The total of each variable in kg, for each tag; unexplained is net, with a sign."""
    grid = {"time", "layer", "latitude", "longitude"}
    kg = output[list(PLACES)] * output.area
    kg = kg.map(lambda x: x.sum(grid & set(x.dims)))
    return kg.assign(unexplained=kg.appeared - kg.vanished)


def misplaced(a, b):
    """Part of the water that lies elsewhere in the other map, given the same total.

    a, b: outputs, or two maps in kg.
    """
    a, b = (x.found * x.area if isinstance(x, xr.Dataset) else x for x in (a, b))
    a, b = np.asarray(a), np.asarray(b)
    return float(abs(a / a.sum() - b / b.sum()).sum() / 2)


def tagged(tag, like, most=np.inf):
    """The tag with the dimensions of `like` and the tags last, and the names of the tags."""
    if isinstance(tag, dict):
        names = xr.DataArray(list(tag), dims="tag", name="tag")
        tag = xr.concat([xr.DataArray(x) for x in tag.values()], names)
    if isinstance(tag, np.ndarray) and tag.ndim:
        raise ValueError("A tag with dimensions should be an xarray.DataArray")
    tag = xr.DataArray(0.0 if tag is None else tag)
    others = [d for d in tag.dims if d not in like.dims]
    if len(others) > 1 or "layer" in others:
        raise ValueError(f"A tag can't have the dimensions {tag.dims}")
    try:
        xr.align(tag, like, join="exact")
    except ValueError as error:
        raise ValueError(
            "The tag has other times or places than the forcing"
        ) from error
    if not (tag.min() >= 0 and tag.max() <= most):  # also if there are NaNs
        raise ValueError(f"A tag should be from 0 to {most}, without missing values")
    names = tag[others[0]] if others else None
    tag = tag if others else tag.expand_dims("tag")
    whole = tag.broadcast_like(like).transpose(*like.dims, ...)  # takes no memory
    return whole.values, names


def periods(time, every):
    """For each interval, the number of its period; and the time at the end of each."""
    order = np.arange(len(time) - 1)
    if not every:
        return 0 * order, time[-1:]
    last = xr.DataArray(order, {"time": time[1:]})
    last = last.resample(time=every, label="right", closed="right").max().dropna("time")
    return np.searchsorted(last.values, order), last.time


def written_down(mixing):
    """The mixing as text for the output, so that two different runs never look the same."""
    if not callable(mixing):
        return str(float(mixing))
    if not inspect.isfunction(mixing) or mixing.__closure__ or mixing.__defaults__:
        raise ValueError("The mixing hides values: write the numbers in the function")
    names = mixing.__code__.co_names
    hidden = [n for n in names if isinstance(mixing.__globals__.get(n), (int, float))]
    if hidden:
        raise ValueError(
            f"The mixing hides {hidden}: write the numbers in the function"
        )
    return inspect.getsource(mixing)


def code():
    """A checksum of the files that decide the numbers: other results have another one."""
    names = ("moves", "flow", "forcing", "atmosphere")
    text = b"".join(Path(__file__).with_name(f"{n}.py").read_bytes() for n in names)
    return hashlib.sha256(text).hexdigest()[:12]


def warn_about(output):
    """The limits are guesses; filter the warnings if you know better."""
    kg, held = budget(output), output.held_back
    net = np.atleast_1d((kg.unexplained / kg.tagged.where(kg.tagged > 0)).values)
    if (net > 0.25).any() or (net < -0.05).any():
        worst = net[np.nanargmax(abs(net))]
        warnings.warn(f"{worst:.0%} of the tagged water is unexplained", stacklevel=4)
    if output.unexplained_weather > 0.15:
        warnings.warn(
            f"{output.unexplained_weather:.0%} of all water comes or goes without a "
            "reason within 12 hours. Are the winds, rain and units right?",
            stacklevel=4,
        )
    if held > 1e-9:
        warnings.warn(
            f"Up to {held:.1%} of the wind in a step was held back: it asked more water "
            "than a cell has. Try a smaller longest_step",
            stacklevel=4,
        )
