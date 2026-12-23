"""The time loop: read ahead, step, save, and continue after a crash.

Rules that make a crash harmless:
- the model state between two outputs is only in memory;
- at an output time, first the output is written, then the checkpoint (the full state in
  double precision). The checkpoint gets its name when it's complete, so it is also the
  proof that all output before it is complete;
- a new run continues from the last checkpoint. What it calculates again is the same,
  to the last bit, so writing over it does no harm.
"""

import fcntl
import hashlib
import json
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numba
import numpy as np
import xarray as xr
import zarr
from zarr.codecs import BloscCodec, Crc32cCodec

from wam2layers.scale import clock, grid, kernel
from wam2layers.scale.store import MissingData, Store

TOTALS = {
    # the order of the totals in kernel.move; None is not used
    "forward": ["tagged_evap", "p_track_upper", "p_track_lower", "losses", "gains"],
    "backward": ["tagged_precip", None, "e_track", "losses", "gains"],
}
STATES = ["s_track_upper_restart", "s_track_lower_restart"]


@dataclass
class Tracer:
    """Water with one label: a region (mask with 0-1) and when to tag (seconds)."""

    name: str
    mask: np.ndarray
    start: int
    end: int  # inclusive, as in main


@dataclass
class Run:
    """Everything that determines the answer. Threads don't, so they are not here."""

    direction: str  # forward or backward
    start: int  # seconds, first and last moment; start < end, also for backward
    end: int
    timestep: int
    output_every: int
    tracers: list[Tracer] = field(repr=False)
    kvf: float = 3.0
    like_main: bool = False  # repeat known bugs of main, to compare with it
    save_state: bool = False  # also write the tracked water itself at output times

    def fingerprint(self, store: Store) -> str:
        parts = [self.direction, self.start, self.end, self.timestep, self.output_every]
        parts += [self.kvf, self.like_main, self.save_state]
        parts += [store.identity]
        digest = hashlib.sha256(json.dumps(parts, sort_keys=True).encode())
        for t in self.tracers:
            digest.update(f"{t.name} {t.start} {t.end}".encode() + t.mask.tobytes())
        return digest.hexdigest()

    def output_times(self) -> list[int]:
        """In order of calculation: every multiple of `output_every`, and the end."""
        sign = 1 if self.direction == "forward" else -1
        steps = (self.end - self.start) // self.timestep
        begin = self.start if sign > 0 else self.end
        times = [begin + sign * self.timestep * n for n in range(1, steps + 1)]
        return [
            t
            for n, t in enumerate(times, 1)
            if t % self.output_every == 0 or n == steps
        ]


def track(
    store, run: Run, folder, log=print, checkpoint_every=1, threads=None
) -> "Results":
    """Track all tracers, or continue where an earlier run in this folder stopped.

    checkpoint_every: number of outputs between checkpoints
    threads: by default 1 for a region and 4 for the globe at 0.25 degrees. More is not
        always faster: starting threads takes time, and the memory is the limit.
    """
    if isinstance(store, (str, Path)):
        store = Store(store)
    if threads is None:
        threads = max(1, min(4, store.ny * store.nx // 100_000))
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
    results = Results.create(folder, store, run)
    with results.lock():
        _track(store, run, results, log, checkpoint_every)
    return results


def _track(store, run, results, log, checkpoint_every):
    sign = 1 if run.direction == "forward" else -1
    dt = run.timestep
    begin = run.start if sign > 0 else run.end
    n_steps = (run.end - run.start) // dt
    periodic = grid.is_globe(store.lon)
    sizes = grid.cell_sizes_of_main if run.like_main else grid.cell_sizes
    area, dx, dy = sizes(store.lat, store.lon)
    n = len(run.tracers)

    work = kernel.Work(store.ny, store.nx)
    totals = np.zeros((n, 5, store.ny, store.nx))
    step, water = results.last_checkpoint()
    if water is None:
        water = np.zeros((n, 2, store.ny, store.nx))
    else:
        log(f"continue at {clock.text(begin + sign * step * dt, store.calendar)}")
    nothing = np.zeros((store.ny, store.nx), "f4")
    masks = [t.mask.astype("f4") for t in run.tracers]
    awake = [w.any() for w in water]

    timer = Timer()
    most_limited = 0.0
    with Reader(store, sign) as reader:
        while step < n_steps:
            before = begin + sign * step * dt  # in the order of calculation
            after = before + sign * dt
            t0, t1 = min(before, after), max(before, after)
            with timer("reading"):
                around = [reader.around(t) for t in (t0, (t0 + t1) / 2, t1)]
            with timer("winds"):
                limited = kernel.winds(
                    work, *around, area, dx, dy, dt, run.kvf, sign, periodic,
                    run.like_main,
                )  # fmt: skip
                most_limited = max(most_limited, limited)
            with timer("tracers"):
                for i, tracer in enumerate(run.tracers):
                    tagging = tracer.start <= before <= tracer.end
                    awake[i] = awake[i] or tagging
                    if awake[i]:  # before the first tagging there is nothing to move
                        kernel.move(
                            work, water[i], totals[i], masks[i] if tagging else nothing,
                            area, dt, run.kvf, sign, periodic,
                        )  # fmt: skip
            step += 1
            if after % run.output_every == 0 or step == n_steps:
                with timer("writing"):
                    results.write(after, totals, water)
                    if step == n_steps or results.number(after) % checkpoint_every == 0:
                        results.save_checkpoint(step, water)
                totals[:] = 0
                log(
                    f"{clock.text(after, store.calendar)}  {timer}  fluxes limited in at "
                    f"most {most_limited:.1%} of the cells"
                )
    results.timer = timer


class Reader:
    """Reads the next input time in a thread, while the model is stepping."""

    def __init__(self, store, sign):
        self.store, self.sign = store, sign
        self.pool = ThreadPoolExecutor(1)
        self.jobs = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.pool.shutdown(cancel_futures=True)

    def get(self, index):
        if index not in self.jobs:
            self.jobs[index] = self.pool.submit(self.store.read, index)
        following = index + self.sign
        if following not in self.jobs and 0 <= following < self.store.n:
            self.jobs[following] = self.pool.submit(self.store.read, following)
        for old in [i for i in self.jobs if (index - i) * self.sign > 2]:
            del self.jobs[old]
        return self.jobs[index].result()

    def around(self, t):
        """Input before and after t, and the weight of the latter."""
        index, rest = divmod(t - self.store.start, self.store.step)
        index = int(index)
        if rest == 0:
            data = self.get(index)
            return data, data, 0.0
        # ask for them in the order of calculation, for the reading ahead
        first, second = (index, index + 1)[:: self.sign]
        a, b = self.get(first), self.get(second)
        before, after = (a, b) if self.sign > 0 else (b, a)
        return before, after, rest / self.store.step


class Results:
    """Output of a run: `results.zarr` with (time, tracer, lat, lon) and checkpoints."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.group = zarr.open_group(self.folder / "results.zarr", mode="r+")
        self.times = self.group["time"][:]
        self.calendar = self.group["time"].attrs["calendar"]
        attrs = dict(self.group.attrs)
        self.fingerprint = attrs["fingerprint"]
        self.direction, self.names = attrs["direction"], attrs["variables"]

    @classmethod
    def create(cls, folder, store, run):
        folder = Path(folder)
        path = folder / "results.zarr"
        fingerprint = run.fingerprint(store)
        if path.exists():
            results = cls(folder)
            if results.fingerprint != fingerprint:
                raise ValueError(
                    f"{folder} has results of a run with other settings or other input. "
                    "Choose another folder, or delete it if you don't need it."
                )
            return results
        folder.mkdir(parents=True, exist_ok=True)
        partial = folder / "results.partial"
        group = zarr.open_group(partial, mode="w")
        times = np.sort(run.output_times())
        assert len(times), "the run is shorter than one time step"
        names = [name for name in TOTALS[run.direction] if name]
        names += STATES if run.save_state else []
        group.attrs.update(
            fingerprint=fingerprint, direction=run.direction, variables=names
        )
        for name, values, attrs in [
            ("time", times, {"units": clock.EPOCH, "calendar": store.calendar}),
            ("tracer", np.array([t.name for t in run.tracers], "U32"), {}),
            ("latitude", store.lat, {"units": "degrees_north"}),
            ("longitude", store.lon, {"units": "degrees_east"}),
        ]:
            array = group.create_array(name, data=values, dimension_names=[name])
            array.attrs.update(attrs)
        shape = (len(run.tracers), store.ny, store.nx)
        for name in names:
            group.create_array(
                name,
                shape=(len(times), *shape),
                dtype="f4",
                chunks=(1, 1, *shape[1:]),
                shards=(1, *shape),
                compressors=[
                    BloscCodec(cname="zstd", clevel=3, shuffle="shuffle", typesize=4),
                    Crc32cCodec(),
                ],
                fill_value=float("nan"),
                dimension_names=["time", "tracer", "latitude", "longitude"],
                attributes={"units": "kg m-2"},
            )
        partial.rename(path)
        return cls(folder)

    def lock(self):
        return Lock(self.folder / "lock")

    def number(self, time):
        return int(np.searchsorted(self.times, time))

    def write(self, time, totals, water):
        index = self.number(time)
        fields = dict(zip(TOTALS[self.direction], np.moveaxis(totals, 1, 0)))
        fields.update(zip(STATES, np.moveaxis(water, 1, 0)))
        for name in self.names:
            self.group[name][index] = fields[name].astype("f4")
            # on the disk before the checkpoint says so, also if the power fails
            with open(self.file(name, index), "rb") as f:
                os.fsync(f.fileno())

    def file(self, name, index):
        return self.folder / "results.zarr" / name / "c" / f"{index}/0/0/0"

    def save_checkpoint(self, step, water):
        new, old = self.folder / "checkpoint.npz", self.folder / "checkpoint-old.npz"
        partial = self.folder / "checkpoint.partial"
        with open(partial, "wb") as f:
            np.savez(f, step=step, water=water, fingerprint=self.fingerprint)
            f.flush()
            os.fsync(f.fileno())
        if new.exists():
            new.replace(old)
        partial.replace(new)

    def last_checkpoint(self):
        """(number of steps done, tracked water), or (0, None)."""
        for name in ("checkpoint.npz", "checkpoint-old.npz"):
            try:
                # reading a zip file checks its checksums
                with np.load(self.folder / name) as saved:
                    if str(saved["fingerprint"]) == self.fingerprint:
                        return int(saved["step"]), saved["water"]
            except (
                FileNotFoundError,
                zipfile.BadZipFile,
                ValueError,
                KeyError,
                EOFError,
            ):
                continue
        return 0, None

    def problems(self) -> list[str]:
        """Read all results; returns what is missing or damaged."""
        found = []
        for name in self.names:
            for index, t in enumerate(self.times):
                try:
                    bad = np.isnan(self.group[name][index]).any()
                    reason = "missing"
                except Exception as error:
                    bad, reason = True, f"damaged ({error})"
                if bad:
                    found.append(
                        f"{name} at {clock.text(int(t), self.calendar)}: {reason}"
                    )
        return found

    def to_xarray(self) -> xr.Dataset:
        decoder = xr.coders.CFDatetimeCoder(use_cftime=True)
        return xr.open_zarr(
            self.folder / "results.zarr",
            chunks=None,
            consolidated=False,
            decode_times=decoder,
        )

    def balance(self, tracer=0) -> dict:
        """Where the water went, in kg, over the whole run. `rest` should be zero."""
        ds = self.to_xarray().isel(tracer=tracer)
        area = grid.cell_sizes(ds.latitude, ds.longitude)[0][None, :, None]
        sums = {n: float((ds[n].values.astype("f8") * area).sum()) for n in self.names}
        _, water = self.last_checkpoint()
        sums["still in the air"] = float((water[tracer] * area).sum())
        return sums


class Lock:
    """Two runs in one folder would write over each other."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.file = open(self.path, "w")
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another run is busy in {self.path.parent}") from None

    def __exit__(self, *_):
        self.file.close()  # a killed process also gives up its lock


class Timer:
    """Adds up the time per part: with timer("reading"): ..."""

    def __init__(self):
        self.parts, self.stack = {}, []

    def __call__(self, name):
        self.stack.append(name)
        return self

    def __enter__(self):
        self.t = time.perf_counter()

    def __exit__(self, *_):
        name = self.stack.pop()
        self.parts[name] = self.parts.get(name, 0) + time.perf_counter() - self.t

    def __str__(self):
        return ", ".join(f"{name} {t:.1f} s" for name, t in self.parts.items())


__all__ = ["MissingData", "Results", "Run", "Tracer", "track"]
