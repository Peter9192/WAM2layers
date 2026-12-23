"""Follow water through the atmosphere: track() for one event, track_each() for many."""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import checks, numerics
from wam2layers.grid import cell_area, cell_sides, goes_around_the_world, region_fraction
from wam2layers.settings import describe_data, settings, to_attrs

STATES = ["s_upper", "s_lower"]
FLUXES = ["fx_upper", "fy_upper", "fx_lower", "fy_lower", "evap", "precip"]
VARIABLES = STATES + FLUXES

ATTRS = {
    "e_track": ("evaporation that later rains out in the region during the event", "kg m-2"),
    "p_track": ("precipitation that evaporated in the region during the event", "kg m-2"),
    "tagged_precip": ("precipitation in the region during the event", "kg m-2"),
    "tagged_evap": ("evaporation in the region during the event", "kg m-2"),
    "left_domain": ("tracked water that crossed the edge of the domain", "kg m-2"),
    "lost": ("tracked water that was cut off because a layer was full", "kg m-2"),
    "gained": ("water that was added to avoid negative amounts", "kg m-2"),
    "s_track_upper": ("tracked water in the upper layer at the end of the period", "kg m-2"),
    "s_track_lower": ("tracked water in the lower layer at the end of the period", "kg m-2"),
}


def track(
    data,
    region,
    event,
    direction="backward",
    lead=None,
    timestep=None,
    kvf=3,
    output="1D",
    check=True,
    like_v3=False,
):
    """Find where the rain of an event came from, or where evaporation rains out.

    Arguments:
        data: dataset from example(), download_era5(), prepare_era5(), two_layers() or
            open_data()
        region: where the rain fell (backward) or the water evaporated (forward). A box
            [west, south, east, north], a path to a shapefile, GeoJSON or netCDF file, or a
            DataArray with numbers from 0 to 1
        event: first and last time. A date without a time is a whole day, so
            ("2021-07-13", "2021-07-14") takes two days, until midnight
        direction: "backward" (from rain to its sources) or "forward" (from evaporation to
            where it rains out)
        lead: how long to follow the water before (backward) or after (forward) the event, for
            example "10D". Default: as far as the data goes
        timestep: in seconds. Default: as long as possible while water doesn't skip cells
        kvf: extra mixing between the layers, as a multiple of the net vertical flux
        output: keep a map for each period of this length, or None for one map in total
        check: False if the checks of the data complain, and you know better
        like_v3: repeat a known error of version 3, to compare with older results

    Returns:
        xarray dataset with maps in kg m-2, which is the same as mm of water. The settings
        are in its attributes.
    """
    if direction not in ("backward", "forward"):
        raise ValueError(f"direction is 'backward' or 'forward', not {direction!r}.")
    backward = direction == "backward"
    data = checks.check_data(data, check)
    mask = region_fraction(data, region)

    # Time is counted in seconds since the start of the data, for any calendar
    clock = Clock(data)
    event_start, event_end, first, last = clock.tracking_period(event, lead, backward)
    checks.check_lead(first, last, event_start, event_end, lead, backward)
    periodic = goes_around_the_world(data)
    checks.check_region(mask, periodic)

    grid = numerics.Grid(area=cell_area(data).astype("float32")[:, None], periodic=periodic)
    fields = Fields(data, clock)
    dt = float(timestep) if timestep else best_timestep(fields, grid, first, last)
    steps = int(round((last - first) / dt))
    if not steps or abs(steps * dt - (last - first)) > 1e-3:
        raise ValueError(
            f"The time step of {dt:g} s doesn't fit in the tracking period of "
            f"{(last - first) / 3600:g} hours. Choose for example "
            f"{min(divisors(clock.interval), key=lambda d: abs(d - dt)):g} s, or leave it out."
        )

    periods = clock.output_periods(first, last, output)
    tag = mask.values
    tracked = {layer: np.zeros_like(tag) for layer in numerics.LAYERS}
    maps, results, limited = None, [], []

    # The times t0 < t1 always run forward; backward we start with the last step
    order = range(steps - 1, -1, -1) if backward else range(steps)
    state = fields.states(first + dt * (steps if backward else 0))
    for i in order:
        t0, t1, middle = first + i * dt, first + (i + 1) * dt, first + (i + 0.5) * dt
        other = fields.states(t0 if backward else t1)
        state0, state1 = (other, state) if backward else (state, other)
        fluxes, part = numerics.limit_fluxes(fields.fluxes(middle), state, grid, dt)
        limited.append(part)
        down = numerics.vertical_flux(fluxes, state0, state1, grid, dt, kvf, like_v3)

        in_event = event_start < middle < event_end
        tracked, happened = numerics.step(
            tracked, fluxes, down, state, other, tag if in_event else 0, grid, dt, kvf, backward
        )
        state = other

        if maps is None:
            maps = {name: np.zeros(tag.shape, "float32") for name in happened}
        for name, field in happened.items():
            maps[name] += field

        # Store the maps at the end of each output period
        period = np.searchsorted(periods, middle) - 1
        following = np.searchsorted(periods, middle + (-dt if backward else dt)) - 1
        if period != following:
            stored = dict(maps, s_track_upper=tracked["upper"], s_track_lower=tracked["lower"])
            results.append((periods[period], periods[period + 1], stored))
            maps = None

    checks.check_result(np.mean(limited), dt)
    used = {
        "region": region,
        "event": event,
        "direction": direction,
        "lead": lead,
        "timestep": dt,
        "kvf": kvf,
        "output": output,
        "check": check,
        "like_v3": like_v3,
    }
    extra = {
        "event_exact": [str(clock.label(t)) for t in (event_start, event_end)],
        "tracked_exact": [str(clock.label(t)) for t in (first, last)],
        "limited_percent": round(100 * float(np.mean(limited)), 3),
    }
    result = _to_dataset(sorted(results, key=lambda r: r[0]), clock, mask, grid, backward)
    result.attrs = to_attrs(used, describe_data(clock.part(data, first, last)), extra)
    return result


def _to_dataset(results, clock, mask, grid, backward):
    names = {"tagged": "tagged_precip", "found": "e_track"}
    if not backward:
        names = {"tagged": "tagged_evap", "found": "p_track"}
    dims = ("time", "latitude", "longitude")
    ds = xr.Dataset(
        {
            names.get(name, name): (dims, np.stack([maps[name] for *_, maps in results]))
            for name in results[0][2]
        },
        coords={
            "time": [clock.label(start) for start, *_ in results],
            "latitude": mask.latitude,
            "longitude": mask.longitude,
            "area": (
                ("latitude", "longitude"),
                np.broadcast_to(grid.area, mask.shape).copy(),
                {"long_name": "area of the grid cell", "units": "m2"},
            ),
        },
    ).assign(region=mask)
    ds.time.attrs["long_name"] = "start of the period"
    for name, (long_name, units) in ATTRS.items():
        if name in ds:
            ds[name].attrs = {"long_name": long_name, "units": units}
    return ds


# ------------------------------------------------------------------------------- many runs


def track_each(data, region, every, start, end, folder, lead="10D", **options):
    """One run for each period between start and end, for instance each month.

    Every finished run is a file in the folder. Runs that are there already are not done
    again, so you can continue after a crash, or add years later. For a cluster: start
    several jobs with different start and end, and the same folder.

    Arguments:
        every: length of the events, such as "1D" or "MS" (months)
        start, end: first and last day
        folder: where the runs are kept
        lead, options: see track(). All runs get the same time step: without `timestep`,
            the one that suits the first run

    Returns:
        dataset with an extra dimension `event`, and one map in total for each run
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = checks.check_data(data, options.get("check", True))
    first_day, last_day = Clock(data).days(start, end)
    use_cftime = not np.issubdtype(data.time.dtype, np.datetime64)
    starts = xr.date_range(
        first_day, last_day, freq=every, use_cftime=use_cftime, calendar=data.time.dt.calendar
    )
    if not len(starts):
        raise ValueError(f"There is no period of '{every}' between {start} and {end}.")
    # The last event ends with the last day
    edges = [str(t)[:19].replace(" ", "T") for t in starts]
    edges.append(str(last_day + pd.Timedelta("1D"))[:19].replace(" ", "T"))

    files, options = [], dict(options, lead=lead, output=None)
    for event in zip(edges[:-1], edges[1:]):
        path = folder / f"{event[0].replace(':', '')}.nc"
        files.append(path)
        if path.exists():
            _same_settings(path, dict(options, region=region, event=event), data)
            options["timestep"] = settings(path)["track"]["timestep"]
            continue
        print(event[0][:10], end=" ", flush=True)
        result = track(data, region, event, **options).squeeze("time", drop=True)
        options["timestep"] = settings(result)["track"]["timestep"]
        # Write under another name first: a file with the real name is always complete
        unfinished = path.with_suffix(f".unfinished-{os.getpid()}")
        result.to_netcdf(unfinished, encoding={v: {"zlib": True} for v in result.data_vars})
        unfinished.rename(path)

    print(f"{len(files)} runs are in {folder}")
    results = [xr.load_dataset(f) for f in files]
    runs = (
        xr.concat(
            [r.drop_vars(["region", "area"]) for r in results],
            pd.Index(starts, name="event"),
            data_vars="all",
            combine_attrs="override",
        )
        .assign(region=results[0].region)
        .assign_coords(area=results[0].area)
    )
    kept = settings(runs)
    kept["track"]["event"] = [edges[0], edges[-1]]
    runs.attrs = to_attrs(
        kept["track"], describe_data(data), {"every": every, "folder": str(folder)}
    )
    return runs


def _same_settings(path, options, data):
    """Runs in one folder should differ in their event only."""
    kept = settings(path)
    clock = Clock(data)
    backward = options.get("direction", "backward") == "backward"
    _, _, first, last = clock.tracking_period(options["event"], options["lead"], backward)
    now = settings(to_attrs(options, describe_data(clock.part(data, first, last))))
    different = [
        f"{name} was {kept['track'].get(name)} and is now {value}"
        for name, value in now["track"].items()
        if value is not None and name != "check" and kept["track"].get(name) != value
    ]
    if kept["data"]["fingerprint"] != now["data"]["fingerprint"]:
        different.append("the data is different")
    if different:
        raise ValueError(
            f"The run in '{path}' was made with other settings: {'; '.join(different)}. "
            "Use another folder, or remove the old runs."
        )


# ------------------------------------------------------------------------- time and reading


class Clock:
    """Times in seconds since the start of the data, so that any calendar works."""

    def __init__(self, data):
        self.times = data.indexes["time"]
        self.seconds = (self.times - self.times[0]).total_seconds().values
        self.last = self.seconds[-1]
        self.interval = float(np.diff(self.seconds).min())

    def label(self, seconds):
        return self.times[0] + pd.Timedelta(seconds=float(seconds))

    def period(self, event):
        """Start and end of an event in seconds. A date without a time is a whole day."""
        if isinstance(event, str) or len(event) != 2:
            raise ValueError(
                f"I can't read the event {event!r}. Give the first and last time, for example "
                "event=('2021-07-13', '2021-07-14') for two whole days."
            )
        start, end = (self._parse(t, is_end) for t, is_end in zip(event, (False, True)))
        if start >= end:
            raise ValueError(f"The event ends before it starts: {event[0]} to {event[1]}.")
        return start, end

    def tracking_period(self, event, lead, backward):
        """Start and end of the event, and of the time that we follow the water."""
        start, end = self.period(event)
        checks.check_event(start, end, self)
        end = min(end, self.last)  # the last hour of the last day is often missing
        lead = _seconds(lead) if lead else np.inf  # as far as the data goes
        if backward:
            return start, end, max(0.0, start - lead), end
        return start, end, start, min(self.last, end + lead)

    def part(self, data, first, last):
        """The data that is used between two moments."""
        i = np.searchsorted(self.seconds, first, side="right") - 1
        return data.isel(time=slice(i, np.searchsorted(self.seconds, last) + 1))

    def _parse(self, time, is_end):
        # Always year-month-day: is 03-04 in March or in April?
        parts = re.fullmatch(
            r"(\d{4})-(\d\d)-(\d\d)(?:[T ](\d\d):(\d\d)(?::(\d\d)(?:\.0*)?)?)?", str(time)
        )
        try:
            numbers = [int(p) for p in parts.groups(default=0)]
            moment = type(self.times[0])(*numbers)  # pandas or cftime, like the data
        except (ValueError, AttributeError):
            raise ValueError(
                f"I can't read the time '{time}'. Write it as '2021-07-13' or '2021-07-13T06:00'."
            ) from None
        whole_day = 86400 if is_end and parts[4] is None else 0
        return (moment - self.times[0]).total_seconds() + whole_day

    def days(self, start, end):
        first, after = self.period((str(start)[:10], str(end)[:10]))
        return self.label(first), self.label(after - 86400)

    def output_periods(self, first, last, output):
        """Edges of the output periods, for instance each midnight."""
        if output is None:
            return np.array([first, last])
        length = _seconds(output)
        midnight = (
            (self.times[0].floor("1D") - self.times[0]).total_seconds()
            if hasattr(self.times[0], "floor")
            else -(self.times[0].hour * 3600 + self.times[0].minute * 60)
        )
        edges = np.arange(midnight, last + length, length)
        return np.unique(np.concatenate([[first], edges[(edges > first) & (edges < last)], [last]]))


def _seconds(length):
    try:
        return pd.Timedelta(length).total_seconds()
    except ValueError:
        raise ValueError(
            f"I can't read the length of time {length!r}. Write '10D' for ten days or '6h' for "
            "six hours."
        ) from None


class Fields:
    """Reads the data in blocks of a day, and interpolates in time."""

    block = 24

    def __init__(self, data, clock):
        self.data = data[VARIABLES].transpose("time", "latitude", "longitude")
        self.seconds = clock.seconds
        dy, dx = cell_sides(data)
        self.dy, self.dx = np.float32(dy), dx.astype("float32")[:, None]
        self.blocks = {}

    def _slice(self, i):
        number = i // self.block
        if number not in self.blocks:
            here = slice(number * self.block, (number + 1) * self.block)
            loaded = self.data.isel(time=here).load(scheduler="synchronous")
            self.blocks = {k: v for k, v in self.blocks.items() if abs(k - number) <= 1}
            self.blocks[number] = {v: loaded[v].values.astype("float32") for v in VARIABLES}
            for name, values in self.blocks[number].items():
                if not np.isfinite(values.sum()):
                    times = self.data.indexes["time"][here]
                    raise checks.DataError(
                        f"{name} has missing values (NaN) between {times[0]} and {times[-1]}. "
                        "Fill them, or track a period without them."
                    )
        return {name: field[i % self.block] for name, field in self.blocks[number].items()}

    def at(self, seconds, names):
        i = int(np.searchsorted(self.seconds, seconds, side="right")) - 1
        before = self._slice(i)
        if self.seconds[i] == seconds:
            return {name: before[name] for name in names}
        after = self._slice(i + 1)
        weight = np.float32((seconds - self.seconds[i]) / (self.seconds[i + 1] - self.seconds[i]))
        return {name: before[name] + weight * (after[name] - before[name]) for name in names}

    def states(self, seconds):
        fields = self.at(seconds, STATES)
        return {"upper": fields["s_upper"], "lower": fields["s_lower"]}

    def fluxes(self, seconds):
        fields = self.at(seconds, FLUXES)
        for name in fields:  # through the cell: from kg m-1 s-1 to kg s-1
            if name.startswith("f"):
                fields[name] = fields[name] * (self.dy if name[1] == "x" else self.dx)
        return fields


def best_timestep(fields, grid, first, last, allowed=0.001, samples=12):
    """The longest time step for which water hardly ever skips a cell.

    At most half of the water may leave a cell in a step. We look at some moments, and let
    this go wrong in 0.1% of the cells (limit_fluxes takes care of those).
    """
    fastest = []
    for t in np.linspace(first, last, samples):
        i = int(np.argmin(np.abs(fields.seconds - t)))
        state, fluxes = fields.states(fields.seconds[i]), fields.fluxes(fields.seconds[i])
        for layer in numerics.LAYERS:
            through = np.abs(fluxes["fx_" + layer]) + np.abs(fluxes["fy_" + layer])
            fastest.append(through / (state[layer] * grid.area))
    interval = float(np.diff(fields.seconds).min())
    longest = 0.5 / max(np.quantile(fastest, 1 - allowed), 0.5 / interval)
    fitting = [option for option in divisors(interval) if option <= longest]
    return float(max(fitting)) if fitting else interval / np.ceil(interval / longest)


def divisors(interval):
    """Time steps in whole minutes that fit in the interval of the data."""
    return [m * 60 for m in range(1, int(interval // 60) + 1) if interval % (m * 60) == 0]
