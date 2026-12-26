"""WAM2layers with the tracking step in Taichi: loops over grid cells, compiled for CPU or GPU.

    python wings/taichi/track.py config.yaml --device cuda --precision f32

Reads the same config and preprocessed data as `wam2layers track`, and writes the totals of
the whole run to one file. An experiment, not supported. Compare with tracking/core.py.

How to read this: a "kernel" is a function that Taichi compiles; the outer loops in it run in
parallel. A "func" can be used inside a kernel. Fields are arrays on the device. Most have two
numbers per cell, [lower, upper], so `s.sum()` is the water in the whole column. Row j counts
from north to south. Kernels treat the plain numbers from `setup` (dt, kvf, ...) as constants.
"""

import argparse
import os
import time
from itertools import pairwise
from pathlib import Path

import numpy as np

if os.environ.get("USE_QUADRANTS"):  # a maintained fork of Taichi
    import quadrants as ti
else:
    import taichi as ti


def setup(area_, dt_, kvf_, periodic_, backward_, shape, device, precision, grad=False):
    """Start Taichi, and make the fields that the kernels below use."""
    global M, N, dt, kvf, periodic, first, turn, backward, area
    global s_in, fx_in, fy_in, precip_in, evap_in
    global s0, s1, s_start, s_end, fx, fy, fz, precip, evap, region
    global fraction, flow_x, flow_y, s_track, found, tagged, losses, gains

    real = getattr(ti, precision)
    ti.init(
        getattr(ti, device), default_fp=real, cpu_max_num_threads=8, log_level=ti.WARN
    )

    (M, N), dt, kvf, periodic, backward = shape, dt_, kvf_, periodic_, backward_
    first = 0 if periodic else 1  # the first column where water can move
    turn = -1 if backward else 1  # backward in time, all fluxes change sign

    def layers(*shape):
        return ti.Vector.field(2, real, shape, needs_grad=grad)

    def surface(*shape):
        return ti.field(real, shape, needs_grad=grad)

    # Input at three times: a timestep can be in two input intervals
    s_in, fx_in, fy_in = [layers(3, M, N) for _ in range(3)]
    precip_in, evap_in = surface(3, M, N), surface(3, M, N)

    s0, s1, fx, fy = [layers(M, N) for _ in range(4)]
    s_start, s_end = (
        (s1, s0) if backward else (s0, s1)
    )  # in the direction of the tracking
    fz, precip, evap, region = [surface(M, N) for _ in range(4)]
    fraction, s_track, found = [layers(M, N) for _ in range(3)]
    flow_x, flow_y = (
        layers(M, N + 1),
        layers(M + 1, N),
    )  # through the west and north faces
    tagged, losses, gains = [surface(M, N) for _ in range(3)]
    area = surface(M)
    area.from_numpy(area_.astype(precision.replace("f", "float")))


arrays = ti.types.ndarray()


@ti.kernel
def put_input(
    n: int, s: arrays, u: arrays, v: arrays, rain: arrays, evaporation: arrays
):
    """Copy numpy arrays with the input at one time to the device."""
    for j, i in fx:
        s_in[n, j, i] = [s[0, j, i], s[1, j, i]]
        fx_in[n, j, i] = [u[0, j, i], u[1, j, i]]
        fy_in[n, j, i] = [v[0, j, i], v[1, j, i]]
        precip_in[n, j, i] = rain[j, i]
        evap_in[n, j, i] = evaporation[j, i]


@ti.kernel
def interpolate(field: ti.template(), given: ti.template(), a: int, b: int, w: float):
    """Interpolate between two of the input times."""
    for j, i in field:
        field[j, i] = given[a, j, i] + w * (given[b, j, i] - given[a, j, i])


@ti.kernel
def limit_wind():
    """At most half of the water in a cell moves per timestep."""
    for j, i in fx:
        limit = s_start[j, i] * area[j] / 2
        moves = (abs(fx[j, i]) + abs(fy[j, i])) * dt
        factor = limit / ti.max(moves, limit, 1e-30)  # not 0 / 0 if there is no water
        fx[j, i] *= factor
        fy[j, i] *= factor


@ti.func
def divergence(j, i):
    """What leaves through the sides, minus what enters. One-sided at the edge of the map."""
    west, east = ti.max(i - 1, 0), ti.min(i + 1, N - 1)
    north, south = ti.max(j - 1, 0), ti.min(j + 1, M - 1)
    dfx = (fx[j, east] - fx[j, west]) / (east - west)
    if periodic:
        dfx = (fx[j, (i + 1) % N] - fx[j, (i - 1) % N]) / 2
    return dfx + (fy[north, i] - fy[south, i]) / (south - north)


@ti.kernel
def close_balance():
    """The vertical flux [kg m-2 s-1, positive downward] is what the balance still needs."""
    for j, i in fz:
        before, after = s0[j, i], s1[j, i]
        mean = (before + after) / 2
        rain = precip[j, i] * mean / mean.sum()
        evaporation = ti.Vector([evap[j, i], 0])
        outflow = divergence(j, i) / area[j]
        residual = after - before + dt * (outflow + rain - evaporation)

        # The error that remains is proportional to the moisture in each layer
        down = residual[0] - after[0] / after.sum() * residual.sum()
        # The gross flux can at most empty the smallest layer
        limit = mean.min() / (kvf + 1)
        fz[j, i] = ti.max(-limit, ti.min(down, limit)) / dt


@ti.func
def advect(flux, behind, ahead):
    """Tag that a flux carries: that of the cell where the water comes from."""
    return ti.select(flux > 0, flux * behind, flux * ahead)


@ti.func
def exchange(down, lower, upper):
    """Tag that goes down with the net flux, and by mixing in both directions."""
    return advect(down, upper, lower) + kvf * abs(down) * (upper - lower)


@ti.kernel
def move_tag(tagging: float):
    """Move the tracked moisture one timestep, in the direction of the tracking."""
    for j, i in fraction:
        fraction[j, i] = ti.min(s_track[j, i] / s_start[j, i], 1)

    # Through the west side of each cell. Nothing moves along the edge of the map
    for j, i in ti.ndrange((1, M - 1), (first, N + 1 - first)):
        west, east = (i - 1) % N, i % N
        eastward = turn * (fx[j, west] + fx[j, east]) / 2
        flow_x[j, i] = advect(eastward, fraction[j, west], fraction[j, east])

    # Through the north side of each cell
    for j, i in ti.ndrange((1, M), (first, N - first)):
        northward = turn * (fy[j - 1, i] + fy[j, i]) / 2
        flow_y[j, i] = advect(northward, fraction[j, i], fraction[j - 1, i])

    for j, i in s_track:
        rain = precip[j, i] * s_start[j, i] / s_start[j, i].sum()
        evaporation = ti.Vector([evap[j, i], 0])
        enters, leaves = evaporation, rain
        if backward:
            enters, leaves = rain, evaporation
        enters *= tagging * region[j, i]

        sides = flow_x[j, i] - flow_x[j, i + 1] + flow_y[j + 1, i] - flow_y[j, i]
        down = exchange(turn * fz[j, i], fraction[j, i][0], fraction[j, i][1])
        out = dt * leaves * fraction[j, i]
        s = s_track[j, i] - out
        s += dt * (sides / area[j] + ti.Vector([down, -down]) + enters)

        # What reaches the edge of the map is lost
        if j == 0 or j == M - 1 or (not periodic and (i == 0 or i == N - 1)):
            losses[j, i] += s.sum()
            s *= 0

        # What doesn't fit in one layer goes to the other one
        too_much = ti.max(s - s_end[j, i], 0)
        s += ti.Vector([too_much[1], too_much[0]]) - too_much
        # Negative values become 0, and what still doesn't fit is lost
        gains[j, i] += ti.max(-s, 0).sum()
        s = ti.max(s, 0)
        losses[j, i] += ti.max(s - s_end[j, i], 0).sum()

        s_track[j, i] = ti.min(s, s_end[j, i])
        found[j, i] += out
        tagged[j, i] += dt * enters.sum()


def step(tagging):
    limit_wind()
    close_balance()
    move_tag(tagging)


def run(config_file, device, precision, show=False):
    """The time loop. Returns the totals of the run, and how long each part took."""
    from wam2layers.config import Config
    from wam2layers.tracking import io
    from wam2layers.tracking.shared import get_times, initialize_tagging_region
    from wam2layers.utils.calendar import round_cftime
    from wam2layers.utils.grid import get_grid_info

    config = Config.from_yaml(config_file)
    grid = io.load_grid(config).to_dataset()
    a, dy, dx = get_grid_info(grid)
    if isinstance(config.tagging_region, Path):
        mask = io.load_tagging_region(config).values
    else:
        mask = initialize_tagging_region(
            config.tagging_region, grid.latitude, grid.longitude
        )
    if mask.ndim > 2:
        raise NotImplementedError("tagging regions that change in time")

    now = time.perf_counter()
    seconds = {}

    def clock(part):
        """Add the time since the previous call to this part of the run."""
        nonlocal now
        ti.sync()  # a graphics card may still be busy
        seconds[part] = seconds.get(part, 0) + time.perf_counter() - now
        now = time.perf_counter()

    backward = config.tracking_direction == "backward"
    settings = a, config.timestep, config.kvf, config.periodic_boundary, backward
    setup(*settings, mask.shape, device, precision)
    region.from_numpy(mask.astype(precision.replace("f", "float")))
    clock("start Taichi")

    slots = [None] * 3  # which input times are on the device

    def load(t):
        """Return where the input at time t is on the device, and put it there if needed."""
        if t not in slots:
            old = (
                slots.index(None)
                if None in slots
                else np.argmax([abs(t - o) for o in slots])
            )
            path = io.input_path(t, config.preprocessed_data_folder)
            domain = str(config.tracking_domain) if config.tracking_domain else None
            data = io.read_input(path, t.strftime("%Y-%m-%dT%H:%M:%S"), domain)
            # Total flux through the side of a grid cell, instead of per m
            fluxes = data["fx"] * dy, (data["fy"] * dx).astype(data["fy"].dtype)
            put_input(int(old), data["s"], *fluxes, data["precip"], data["evap"])
            slots[old] = t
        return slots.index(t)

    def between(t):
        """Input times around t, and how far t is between them."""
        start = round_cftime(t, config.input_frequency, "floor")
        end = round_cftime(t, config.input_frequency, "ceil")
        weight = (t - start) / (end - start) if end > start else 0
        return load(start), load(end), weight

    names = ["e_track", "tagged_precip"] if backward else ["p_track", "tagged_evap"]
    fields = dict(zip([*names, "losses", "gains"], [found, tagged, losses, gains]))
    totals = dict.fromkeys(fields, 0)
    gui = ti.GUI("Tracked moisture", (4 * N, 4 * M)) if show else None

    times = get_times(config)
    for n, (t_start, t_end) in enumerate(pairwise(times)):
        t0, t1 = sorted([t_start, t_end])  # always forward in time
        th = t0 + (t1 - t0) / 2
        at_start, at_end, halfway = between(t0), between(t1), between(th)
        clock("load input")

        interpolate(s0, s_in, *at_start)
        interpolate(s1, s_in, *at_end)
        interpolate(fx, fx_in, *halfway)
        interpolate(fy, fy_in, *halfway)
        # Averages over the interval that ends at their time label
        interpolate(precip, precip_in, halfway[1], halfway[1], 0)
        interpolate(evap, evap_in, halfway[1], halfway[1], 0)
        step(config.tagging_start_date <= th <= config.tagging_end_date)
        clock("other steps" if n else "first step, with compiling")

        # Add up per day in double precision: single precision would lose small amounts
        if t_end.hour == t_end.minute == 0 or t_end == times[-1]:
            for name, field in fields.items():
                totals[name] = totals[name] + field.to_numpy().astype("float64")
                field.fill(0)
            clock("collect output")
        if show and n % 5 == 0:
            image = np.repeat(np.repeat(s_track.to_numpy().sum(-1)[::-1].T, 4, 0), 4, 1)
            gui.set_image(np.sqrt(image / image.max()))
            gui.show()

    output = grid[[]].assign(
        s_track=(("latitude", "longitude", "layer"), s_track.to_numpy())
    )
    for name, total in totals.items():
        output[name] = (("latitude", "longitude", "layer")[: total.ndim], total)
    return output, a, seconds


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, vulkan or metal")
    parser.add_argument("--precision", default="f32", help="f32 or f64")
    parser.add_argument("--show", action="store_true", help="live view in a window")
    args = parser.parse_args()

    output, a, seconds = run(args.config, args.device, args.precision, args.show)
    path = Path(f"taichi_{Path(args.config).stem}_{args.device}_{args.precision}.nc")
    output.to_netcdf(path)
    tag, back = ("tagged_precip", "e_track") if backward else ("tagged_evap", "p_track")
    share = (output[back].sum("layer") * a[:, None]).sum() / (
        output[tag] * a[:, None]
    ).sum()
    print(f"{path}: found {share.item():.4%}")
    for part, time_spent in seconds.items():
        print(f"{part:>28}: {time_spent:6.2f} s")
