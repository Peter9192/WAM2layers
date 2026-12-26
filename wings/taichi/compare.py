"""Compare the Taichi step in track.py with the numpy step of the package.

python wings/taichi/compare.py same --device cpu --precision f64
python wings/taichi/compare.py speed --device cuda --precision f32 --grid 721 1440
python wings/taichi/compare.py derivative
python wings/taichi/compare.py run taichi_backward_cpu_f64.nc "output/backtrack_*.nc"
"""

import argparse
import time

import numpy as np
import track
import xarray as xr
from track import ti

from wam2layers.tracking import core

DT, KVF = 480, 3


def made_up_weather(shape, strength=1.0, seed=0):
    """Smooth random weather. A strength above 1 is wild enough to reach all limits."""
    rng = np.random.default_rng(seed)
    y, x = np.linspace(0, np.pi, shape[0])[:, None], np.linspace(0, 2 * np.pi, shape[1])

    def waves(size):
        k, l, phase = rng.integers(1, 6, (3, 2, 5))
        parts = [
            np.sin(p + a * x) * np.cos(b * y) for a, b, p in zip(k[0], l[0], phase[0])
        ]
        other = [
            np.sin(p + a * x) * np.cos(b * y) for a, b, p in zip(k[1], l[1], phase[1])
        ]
        return size * np.stack([sum(parts), sum(other)]) / 5

    area = 7e8 * np.sin(np.linspace(0.05, np.pi - 0.05, shape[0]))
    s0 = np.array([15, 8])[:, None, None] + waves(6)
    s1 = np.maximum(s0 + waves(0.5 * strength), 0.1)
    fx, fy = waves(4e6 * strength), waves(3e6 * strength)
    precip, evap = np.maximum(waves(1e-3 * strength), 0)[0], np.abs(waves(5e-5))[0]
    region = np.zeros(shape)
    region[shape[0] // 3 : shape[0] // 2, : shape[1] // 2] = (
        1  # also at the western edge
    )
    return area, s0, s1, fx, fy, precip, evap, region


def numpy_step(s_track, weather, backward, periodic):
    """The same as in run_experiment, in tracking/run.py."""
    area, s0, s1, fx, fy, precip, evap, region = weather
    settings = {"area": area[:, None], "dt": DT, "kvf": KVF, "periodic_x": periodic}
    s_start = s1 if backward else s0
    fx, fy, factor = core.stabilize_fluxes(fx, fy, s_start * area[:, None], DT)
    fz = core.calculate_fz(fx, fy, precip, evap, s0, s1, **settings)
    rain = precip * s_start / s_start.sum(axis=0)
    evaporation = np.stack([evap, 0 * evap])
    if backward:
        flux = s1, s0, -fx, -fy, -fz, region * rain, evaporation
    else:
        flux = s0, s1, fx, fy, fz, region * evaporation, rain
    return core.track_step(s_track, *flux, **settings), (factor < 1).mean()


def send(weather, dtype):
    """Put the weather in the fields of track.py."""
    names = ["s0", "s1", "fx", "fy", "precip", "evap", "region"]
    for name, values in zip(names, weather[1:]):
        values = np.moveaxis(values, 0, -1) if values.ndim == 3 else values
        getattr(track, name).from_numpy(np.ascontiguousarray(values, dtype))


def same(args):
    dtype = args.precision.replace("f", "float")
    for backward in [True, False]:
        for periodic in [True, False]:
            shape = (40, 60)
            area = made_up_weather(shape)[0]
            track.setup(
                area, DT, KVF, periodic, backward, shape, args.device, args.precision
            )
            # Start nearly full, so that water also has to move to the other layer
            s_track, totals = 0.9 * made_up_weather(shape)[1], [0, 0, 0]
            track.s_track.from_numpy(np.moveaxis(s_track, 0, -1).astype(dtype))
            for n in range(20):
                weather = made_up_weather(shape, strength=5, seed=n)
                (s_track, *books), limited = numpy_step(
                    s_track, weather, backward, periodic
                )
                totals = [total + new for total, new in zip(totals, books)]
                send(weather, dtype)
                track.step(1)
            print(
                f"{backward=}, {periodic=}, wind limited in {limited:.0%} of the cells"
            )
            fields = [track.s_track, track.found, track.losses, track.gains]
            for name, expected, field in zip(
                ["s_track", "found", "losses", "gains"], [s_track, *totals], fields
            ):
                result = field.to_numpy()
                result = np.moveaxis(result, -1, 0) if result.ndim == 3 else result
                error = np.abs(result - expected).max() / np.abs(expected).max()
                print(
                    f"  {name:8} max {expected.max():8.3g}, largest difference {error:.1e}"
                )


def speed(args):
    dtype = args.precision.replace("f", "float")
    shape = tuple(args.grid)
    weather = made_up_weather(shape)
    weather32 = [weather[0], *[w.astype("float32") for w in weather[1:]]]  # as on file

    def repeat(step, finish, n):
        times = []
        for _ in range(5):
            start = time.perf_counter()
            for _ in range(n):
                step()
            finish()
            times.append((time.perf_counter() - start) / n * 1000)
        print(
            f"{np.median(times):8.2f} ms per step (from {min(times):.2f} to {max(times):.2f})"
        )

    if args.device == "numpy":
        s_track = np.zeros((2, *shape))
        repeat(
            lambda: numpy_step(s_track, weather32, True, True), lambda: None, args.steps
        )
        return
    start = time.perf_counter()
    track.setup(weather[0], DT, KVF, True, True, shape, args.device, args.precision)
    send(weather, dtype)
    track.step(1)
    ti.sync()
    print(f"{time.perf_counter() - start:8.2f} s to start, compile and do one step")
    repeat(lambda: track.step(1), ti.sync, args.steps)


def derivative(args):
    """How does the tag in the lower layer respond to evaporation, in each of the cells?"""
    shape = (40, 60)
    weather = made_up_weather(shape)
    setup = weather[0], DT, KVF, True, False, shape, args.device, "f64", True
    track.setup(*setup)
    left = ti.field(ti.f64, (), needs_grad=True)
    before = np.moveaxis(weather[1], 0, -1) * [0.8, 0.2]

    @ti.kernel
    def add_up():
        for j, i in track.s_track:
            left[None] += track.s_track[j, i][0]

    def result(evap):
        send([*weather[:6], evap, weather[7]], "float64")
        track.s_track.from_numpy(before)
        left[None] = 0
        track.step(1)
        add_up()
        return left[None]

    evap = weather[6]
    send(weather, "float64")
    track.s_track.from_numpy(before)
    with ti.ad.Tape(left):
        track.step(1)
        add_up()
    gradient = track.evap.grad.to_numpy()
    for cell in [(15, 10), (15, 50), (30, 20)]:
        small = np.zeros(shape)
        small[cell] = 1e-7
        expected = (result(evap + small) - result(evap - small)) / 2e-7
        print(f"{cell}: Taichi {gradient[cell]:.6f}, finite difference {expected:.6f}")


def run(args):
    ours = xr.open_dataset(args.files[0])
    theirs = xr.open_mfdataset(args.files[1], combine="by_coords", decode_times=False)
    pairs = {"e_track": ("e_track", 0), "tagged_precip": ("tagged_precip", None)}
    pairs |= {"p_track_lower": ("p_track", 0), "p_track_upper": ("p_track", 1)}
    pairs |= {"tagged_evap": ("tagged_evap", None), "losses": ("losses", None)}
    for name, (ours_name, layer) in pairs.items():
        if name in theirs:
            expected = theirs[name].astype("float64").sum("time").values
            result = ours[ours_name].values
            result = result if layer is None else result[..., layer]
            error = np.abs(result - expected).max() / np.abs(expected).max()
            print(f"{name:14} largest difference {error:.1e} of the maximum")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["same", "speed", "derivative", "run"])
    parser.add_argument("files", nargs="*")
    parser.add_argument("--device", default="cpu", help="also numpy, for speed")
    parser.add_argument("--precision", default="f64")
    parser.add_argument("--grid", nargs=2, type=int, default=[121, 321])
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    globals()[args.what](args)
