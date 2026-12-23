"""Run an experiment from a WAM2layers config file, one output file at a time."""

import time

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

from linearwam import io, track
from linearwam.physics import MAIN, Physics, Weather, make_grid


def periods(start, end, frequency):
    """Split the time from start to end at whole multiples of the output frequency."""
    first = (start - np.datetime64(0, "s")) // frequency + 1
    last = -(-(end - np.datetime64(0, "s")) // frequency)
    inner = [np.datetime64(0, "s") + n * frequency for n in range(first, last)]
    edges = [start, *inner, end]
    return list(zip(edges[:-1], edges[1:]))


def load_period(config, start, end, dtype="float32") -> tuple[Weather, track.Steps]:
    """Weather and time steps for one period, on the device where JAX runs."""
    dt = np.timedelta64(config.timestep, "s")
    n = int((end - start) / dt)
    first = start - (start - np.datetime64(0, "s")) % config.input_frequency
    if first != start:
        raise ValueError("Tracking and output should start at an input time")
    # Tagging counts from the side of the time step where the tracking starts
    k = np.arange(n) + (config.tracking_direction == "backward")
    moments = start + k * dt
    tagging = (moments >= config.tagging_start_date) & (moments <= config.tagging_end_date)
    steps = track.make_steps(n, config.input_frequency / dt, tagging, dtype)
    last = first + -(-(end - first) // config.input_frequency) * config.input_frequency
    return jax.tree.map(jnp.asarray, (io.read_weather(config, first, last, dtype), steps))


def run(config, method="linear", regions=None, dtype="float32", physics=None, write=True):
    """Track, write an output file per period, and return the sum of all periods.

    method: "linear" (backward tracking is the exact transpose of forward tracking)
        or "main" (as WAM2layers does it, including limits that aren't linear).
    regions: [region, latitude, longitude], to track many regions together. Without this,
        the region from the config is used.
    """
    lat, lon = io.read_coordinates(config)
    if physics is None:
        physics = MAIN if method == "main" else Physics()
    physics = physics._replace(kvf=config.kvf, periodic=config.periodic_boundary)
    # The reference has cell areas in the precision of the coordinates
    grid = make_grid(lat, lon, physics.periodic, None if method == "main" else "float64")
    grid = jax.tree.map(lambda x: x.astype(dtype), grid)
    if regions is None:
        regions = io.read_region(config, lat, lon)[None]
    regions = jnp.asarray(regions, dtype)

    is_backward = config.tracking_direction == "backward"
    scheme = {
        ("main", True): track.backward,
        ("main", False): track.forward,
        ("linear", True): track.adjoint,
        ("linear", False): track.forward,
    }[method, is_backward]
    as_fraction = scheme is track.adjoint

    state = jnp.zeros((len(regions), 2, lat.size, lon.size), dtype)
    todo = periods(config.tracking_start_date, config.tracking_end_date, config.output_frequency)
    if is_backward:
        todo.reverse()

    def moisture(data):  # at the time that we have reached
        return data.s0[0 if is_backward else -1]

    if config.restart:
        begin = todo[0][1] if is_backward else todo[0][0]
        with xr.open_dataset(io.output_file(config, begin)) as ds:
            names = "s_track_upper_restart", "s_track_lower_restart"
            state = jnp.asarray(np.stack([ds[x].values[0] for x in names])[None], dtype)
        if as_fraction:
            state = state / io.read_weather(config, begin, begin, dtype).s0[0]

    totals, timing = None, {"reading": 0.0, "stepping": 0.0, "writing": 0.0}
    for start, end in todo:
        clock = [time.perf_counter()]
        data, steps = load_period(config, start, end, dtype)
        clock.append(time.perf_counter())
        state, out = scheme(state, regions, data, steps, grid, float(config.timestep), physics)
        jax.block_until_ready((state, out))
        clock.append(time.perf_counter())
        tagged = state * moisture(data) * grid.interior if as_fraction else state
        fields = out | {"s_track_upper_restart": tagged[:, 0], "s_track_lower_restart": tagged[:, 1]}
        if write and len(regions) == 1:
            now = start if is_backward else end
            attrs = {"title": f"Moisture tracking, {config.tracking_direction}, method {method}"}
            io.write_output(config, now, lat, lon, {k: v[0] for k, v in fields.items()}, attrs)
        clock.append(time.perf_counter())
        for name, seconds in zip(timing, np.diff(clock)):
            timing[name] += seconds
        totals = out if totals is None else track.total(totals, out)
    return {"totals": totals, "state": state, "grid": grid, "timing": timing,
            "latitude": lat, "longitude": lon, "moisture": moisture(data), "regions": regions}


def budget(result):
    """Sources of the rain in each region, as a part of that rain (backward, linear)."""
    area = result["grid"].area
    sums = {k: (v * area).sum((-2, -1)) for k, v in result["totals"].items()}
    left = (result["state"] * result["moisture"] * result["grid"].interior * area).sum((1, 2, 3))
    rain = sums.pop("tagged_precip")
    return {k: np.asarray(v / rain) for k, v in (sums | {"atmosphere": left}).items()}
