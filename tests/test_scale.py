"""Tests for wam2layers.scale. Most use made-up weather that reaches the limits of the
model (see scale/example.py); `main` is the reference where possible."""

import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from wam2layers.preprocessing import pressure_levels
from wam2layers.scale import clock, demo, grid, kernel, periods, sources, track
from wam2layers.scale.example import Example
from wam2layers.scale.layers import two_layers
from wam2layers.scale.prepare import prepare
from wam2layers.scale.settings import Settings, mask
from wam2layers.scale.store import MissingData, Region, Store, from_main
from wam2layers.tracking import backtrack, forwardtrack

DATA = Path("tests/test_data")
VERIFY = DATA / "verify_output"


def quiet(*_):
    pass


def assert_same(a, b):
    """The same to the last bit."""
    assert a.names == b.names
    for name in a.names:
        x, y = a.group[name][:], b.group[name][:]
        assert np.isfinite(x).all()
        np.testing.assert_array_equal(x, y, name)
    np.testing.assert_array_equal(a.last_checkpoint()[1], b.last_checkpoint()[1])


def assert_close(mine, reference, tolerance, name=""):
    reference = np.squeeze(np.asarray(reference, "f8"))
    largest = np.abs(reference).max()
    assert np.isfinite(mine).all() and np.isfinite(reference).all()
    difference = np.abs(mine - reference).max()
    assert difference <= tolerance * largest, f"{name}: {difference / largest:.1e}"


@pytest.fixture(scope="module")
def globe(tmp_path_factory):
    """Two-layer data for four days, every hour, on a small globe."""
    path = tmp_path_factory.mktemp("globe") / "two_layers.zarr"
    return prepare(path, Example, (46, 72, 1, 4), log=quiet, per_piece=5)


def run_for(store, direction="backward", boxes=((-10, 36, 30, 60),), **kwargs):
    start, end = int(store.times[0]), int(store.times[-1])
    tracers = [
        track.Tracer(f"box {i}", mask(b, store), start, end)
        for i, b in enumerate(boxes)
    ]
    options = dict(timestep=480, output_every=6 * 3600) | kwargs
    return track.Run(direction, start, end, tracers=tracers, **options)


# The same answer as main --------------------------------------------------------------
def config_for(tmp_path, name, **changes):
    text = yaml.safe_load((DATA / name).read_text())
    text |= {
        "preprocessed_data_folder": str(tmp_path / "pre"),
        "output_folder": str(tmp_path / "out"),
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(text | changes))
    return path


def test_two_layers_from_files(tmp_path):
    settings = Settings(config_for(tmp_path, "config_rhine.yaml"))
    store = settings.prepare(log=quiet)
    file = VERIFY / "preprocessed_data/2022-08-31_fluxes_storages.nc"
    with xr.open_dataset(file) as expected:
        for k, name in enumerate(kernel.FIELDS):
            assert_close(store.data[:, k], expected[name], 1e-6, name)


def test_pressure_levels_like_main():
    """The walk down the column gives what main gets by inserting and sorting levels."""

    class Config:
        pressure_boundary_factor, pressure_boundary_offset = Example.boundary

    raw = Example(23, 36).read(7)
    dims = ("level", "latitude", "longitude")
    level = xr.Dataset({n: (dims, raw[n]) for n in "quv"}, coords={"level": raw["p"]})
    surface = xr.Dataset({n: (dims[1:], raw[n]) for n in ("ps", "qs", "us", "vs")})
    assert (raw["ps"] < 85000).any(), "some levels should be below the surface"
    level, split = pressure_levels.extend_pressurelevels(level, surface, Config)
    level, dp = pressure_levels.interp_dp_midpoints(level)
    level = pressure_levels.mask_below_surface_data(level, surface["ps"])
    water = level["q"] * dp / 9.80665
    upper = level["p"] < split.broadcast_like(level["p"])
    out = two_layers(raw, Example.boundary)
    for layer, inside in ((0, upper), (1, ~upper)):
        for k, wind in (
            (kernel.S, 1),
            (kernel.FX, level["u"]),
            (kernel.FY, level["v"]),
        ):
            expected = (water * wind).where(inside).sum("level")
            assert_close(out[k + layer], expected, 1e-6)


@pytest.mark.parametrize(
    "name, mode, day",
    [
        ("config_rhine.yaml", backtrack, "2022-08-31"),
        ("config_west_africa.yaml", forwardtrack, "1979-07-01"),
    ],
)
def test_tracking_like_main(tmp_path, name, mode, day):
    (tmp_path / "pre").mkdir()
    shutil.copy(
        VERIFY / f"preprocessed_data/{day}_fluxes_storages.nc", tmp_path / "pre"
    )
    config = config_for(tmp_path, name)
    mode.run_experiment(config)
    store = from_main(tmp_path / "pre", tmp_path / "two_layers.zarr")
    run = Settings(config).run(store, like_main=True)
    results = track.track(store, run, tmp_path / "scale", log=quiet)
    compare_with_main(results, tmp_path / "out", expected_files=4)


def compare_with_main(results, folder, expected_files, tolerance=2e-6):
    ds = results.to_xarray().isel(tracer=0)
    files = sorted(folder.glob("*track_*.nc"))
    assert len(files) == len(ds.time) == expected_files
    decoder = xr.coders.CFDatetimeCoder(use_cftime=True)
    for file in files:
        with xr.open_dataset(file, decode_times=decoder) as expected:
            mine = ds.sel(time=expected.time.values[0])
            storage = float(expected.s_track_lower_restart.max())
            for name in ds.data_vars:
                a, b = mine[name].values, expected[name].values.squeeze()
                if name in ("losses", "gains"):  # may be nothing but rounding errors
                    assert np.abs(a - b).max() <= tolerance * storage, name
                else:
                    assert_close(a, b, tolerance, name)


@pytest.mark.parametrize("direction, mode", [("backward", backtrack), ("forward", forwardtrack)])  # fmt: skip
def test_globe_like_main(tmp_path, direction, mode):
    """A globe with poles and dateline, compared with main on the same input."""
    source = Example(46, 72, 1, 2)
    # main divides by zero without wind; that is another test
    read = source.read

    def windy(index):
        raw = read(index)
        return raw | {n: raw[n] + 0.01 for n in ("u", "v", "us", "vs")}

    dims = ("time", "latitude", "longitude")
    pre = tmp_path / "pre"
    pre.mkdir()
    fields = np.stack([two_layers(windy(i), source.boundary) for i in range(49)])
    dates = [clock.to_cftime(int(t), source.calendar) for t in source.times]
    ds = xr.Dataset(
        {name: (dims, fields[:, k]) for k, name in enumerate(kernel.FIELDS)},
        coords={"time": dates, "latitude": source.lat, "longitude": source.lon},
    )
    for day in range(3):
        part = ds.isel(time=slice(day * 24, day * 24 + 24))
        part.to_netcdf(pre / f"{dates[day * 24]:%Y-%m-%d}_fluxes_storages.nc")
    first, last = (f"{d:%Y-%m-%dT%H:%M}" for d in (dates[0], dates[-1]))
    dated = {
        f"{kind}_{side}_date": when
        for kind in ("preprocess", "tracking", "tagging")
        for side, when in (("start", first), ("end", last))
    }
    # Steps of 1350 s pass the input times, and are long enough to reach the limit of the
    # horizontal flux in the fast wind at 80 degrees north, inside the tagging region
    config = config_for(
        tmp_path, "config_rhine.yaml", calendar="360_day", timestep=1350,
        tracking_direction=direction, tagging_region=[160, -40, -120, 80],
        periodic_boundary=True, **dated,
    )  # fmt: skip
    mode.run_experiment(config)
    store = from_main(pre, tmp_path / "two_layers.zarr")
    run = Settings(config).run(store, like_main=True)
    results = track.track(store, run, tmp_path / "scale", log=quiet)
    compare_with_main(results, tmp_path / "out", expected_files=8)

    totals = results.to_xarray()
    assert (
        totals.losses[:, 0, 1:-1].max() > 1e-3
    ), "the limit of the storage isn't reached"
    assert (totals.s_track_lower_restart.isel(longitude=0) > 0).any(), "not at dateline"


def test_example_reaches_the_limits(globe):
    """The tests above and below are only useful if they do."""
    work = kernel.Work(globe.ny, globe.nx)
    area, dx, dy = grid.cell_sizes(globe.lat, globe.lon)
    before, after = globe.read(5), globe.read(6)
    around = [(before, after, w) for w in (0.1, 0.15, 0.2)]
    limited = kernel.winds(work, *around, area, dx, dy, 480, 3, 1, True, False)
    assert limited > 0.01, "horizontal flux"
    limit = np.min((work.s0 + work.s1) / 2, axis=0) / 4 / 480
    assert (abs(work.fz) > 0.999 * limit)[:, 1:-1].any(), "vertical flux"
    assert (abs(work.fz) <= 1.001 * limit).all()


# The same to the last bit ---------------------------------------------------------------
BOXES = [(-10, 36, 30, 60), (170, -25, -170, -10), (-180, 70, 180, 80)]


def test_any_number_of_threads(globe, tmp_path):
    run = run_for(globe, boxes=BOXES[:1])
    one, many = (
        track.track(globe, run, tmp_path / str(n), log=quiet, threads=n) for n in (1, 7)
    )
    assert_same(one, many)


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_one_or_many_regions(globe, tmp_path, direction):
    run = run_for(globe, direction, BOXES)
    together = track.track(globe, run, tmp_path / "all", log=quiet)
    for i, box in enumerate(BOXES):
        run = run_for(globe, direction, [box])
        alone = track.track(globe, run, tmp_path / str(i), log=quiet)
        for name in alone.names:
            a, b = alone.group[name][:, 0], together.group[name][:, i]
            assert a.any() or name == "gains"
            np.testing.assert_array_equal(a, b)


def test_pieces_and_workers(globe, tmp_path):
    """How the data is divided over files and processes makes no difference."""
    other = prepare(
        tmp_path / "x.zarr", Example, (46, 72, 1, 4), log=quiet, per_piece=7, workers=2
    )
    assert other.n_pieces != globe.n_pieces
    np.testing.assert_array_equal(other.data[:], globe.data[:])


def turned(store, path, columns):
    """The same weather, on a globe that starts at another longitude."""
    new = Store.create(path, store.lat, store.lon, store.times, store.calendar)
    data = np.roll(store.data[:], columns, axis=-1)
    for number in range(new.n_pieces):
        steps = new.piece(number)
        new.write(number, data[steps.start : steps.stop])
    return new


@pytest.mark.parametrize("like_main", [False, True])
def test_dateline_is_nothing_special(globe, tmp_path, like_main):
    """Turning the earth 90 degrees only turns the result. In main it doesn't, because of
    the vertical flux at the first and last longitude."""
    results = []
    for columns in (0, 18):
        store = turned(globe, tmp_path / f"{columns}.zarr", columns)
        run = run_for(store, boxes=[(-180, -60, 180, 70)], like_main=like_main)
        results.append(track.track(store, run, tmp_path / f"r{columns}", log=quiet))
    a, b = (r.group["e_track"][:] for r in results)
    assert np.array_equal(np.roll(a, 18, axis=-1), b) != like_main


def test_region_across_the_dateline(globe, tmp_path):
    """A region looks the same as the same region somewhere else on a turned globe."""
    store = turned(globe, tmp_path / "turned.zarr", 36)
    across, inside = Region(globe, 140, -40, -140, 40), Region(store, -40, -40, 40, 40)
    # across the dateline, main leaves out the bounds themselves
    inside.columns = inside.columns[1:-1]
    inside.nx -= 2
    inside.lon = inside.lon[1:-1]
    results = []
    for i, region in enumerate((across, inside)):
        box = [(170, -20, -170, 10), (-10, -20, 10, 10)][i]
        run = run_for(region, boxes=[box])
        results.append(track.track(region, run, tmp_path / str(i), log=quiet))
    assert results[0].group["losses"][:].max() > 0
    assert_same(*results)


# Crashes and damage ---------------------------------------------------------------------
def test_killed_while_tracking(globe, tmp_path):
    """Kill a run at random moments. Slow writing makes it likely to hit a write."""
    run = run_for(globe, boxes=BOXES)
    whole = track.track(globe, run, tmp_path / "whole", log=quiet)
    code = f"""
import sys; sys.path.insert(0, "tests")
from test_scale import *
globe = Store({str(globe.path)!r})
track.track(globe, run_for(globe, boxes=BOXES), {str(tmp_path / "killed")!r}, log=quiet)
"""
    kills = 0
    random = np.random.default_rng(0)
    checkpoint = tmp_path / "killed" / "checkpoint.npz"
    steps = set()
    while kills < 5:
        process = subprocess.Popen([sys.executable, "-c", code])
        # wait until it is really tracking
        before = checkpoint.stat().st_mtime_ns if checkpoint.exists() else 0
        while process.poll() is None:
            now = checkpoint.stat().st_mtime_ns if checkpoint.exists() else 0
            if now != before:
                break
            time.sleep(0.001)
        time.sleep(random.random() * 0.05)
        if process.poll() is not None:
            break
        process.kill()
        process.wait()
        kills += 1
        steps.add(track.Results(tmp_path / "killed").last_checkpoint()[0])
    assert kills >= 2 and len(steps) >= 2, "it wasn't killed halfway"
    continued = track.track(globe, run, tmp_path / "killed", log=quiet)
    assert continued.problems() == []
    assert_same(whole, continued)


def test_killed_at_every_step_of_saving(globe, tmp_path):
    """Kill the process just before each fsync and rename: between two outputs, between
    output and checkpoint, and halfway the exchange of the checkpoints."""
    run = run_for(globe)
    whole = track.track(globe, run, tmp_path / "whole", log=quiet)
    code = f"""
import os, pathlib, signal, sys; sys.path.insert(0, "tests")
from test_scale import *
globe = Store({str(globe.path)!r})
left = int(sys.argv[1])
saving = False
write = track.Results.write
def start_counting(*args):
    global saving
    saving = True
    return write(*args)
track.Results.write = start_counting
def deadly(function):
    def call(*args):
        global left
        left -= saving
        if left < 0:
            os.kill(os.getpid(), signal.SIGKILL)
        return function(*args)
    return call
track.os.fsync = deadly(os.fsync)
pathlib.Path.replace = deadly(pathlib.Path.replace)
track.track(globe, run_for(globe), {str(tmp_path / "killed")!r}, log=quiet)
"""
    # with four variables, each output has 4 renames (by Zarr) and 4 fsyncs; then the
    # checkpoint has 1 fsync and, after the first time, 2 renames
    for moment in (3, 8, 9, 10, 11, 14):
        out = subprocess.run([sys.executable, "-c", code, str(moment)])
        assert out.returncode == -signal.SIGKILL, "it should have been killed"
        done = track.Results(tmp_path / "killed").last_checkpoint()[0] * 480
        first_outputs = done // (6 * 3600)
        results = track.Results(tmp_path / "killed")
        for index in range(len(results.times) - first_outputs, len(results.times)):
            for name in results.names:  # the checkpoint promises that these are there
                assert np.isfinite(results.group[name][index]).all()
    continued = track.track(globe, run, tmp_path / "killed", log=quiet)
    assert_same(whole, continued)


def test_lost_and_damaged_input(globe, tmp_path):
    copy = tmp_path / "copy.zarr"
    shutil.copytree(globe.path, copy)
    store = Store(copy)
    run = run_for(store)
    file = store.file(3)
    good = file.read_bytes()

    file.unlink()
    with pytest.raises(MissingData, match="missing"):
        track.track(store, run, tmp_path / "lost", log=quiet)

    middle = len(good) // 2
    damaged = good[:middle] + bytes([good[middle] ^ 1]) + good[middle + 1 :]
    file.write_bytes(damaged)
    with pytest.raises(MissingData, match="damaged"):
        track.track(store, run, tmp_path / "lost", log=quiet)

    # repair, and continue the same run
    file.unlink()
    assert store.missing() == [3]
    prepare(copy, Example, (46, 72, 1, 4), log=quiet, per_piece=5)
    assert file.read_bytes() == good
    continued = track.track(store, run, tmp_path / "lost", log=quiet)
    assert_same(track.track(globe, run, tmp_path / "good", log=quiet), continued)


def test_damaged_checkpoint_and_results(globe, tmp_path):
    run = run_for(globe)
    results = track.track(globe, run, tmp_path / "run", log=quiet)
    last = results.last_checkpoint()
    checkpoint = tmp_path / "run" / "checkpoint.npz"
    content = checkpoint.read_bytes()
    checkpoint.write_bytes(content[: len(content) // 2])
    step, _ = results.last_checkpoint()
    assert 0 < step < last[0], "it should use the one before"
    track.track(globe, run, tmp_path / "run", log=quiet)
    np.testing.assert_array_equal(results.last_checkpoint()[1], last[1])

    assert results.problems() == []
    results.file("e_track", 2).unlink()
    assert len(results.problems()) == 1 and "missing" in results.problems()[0]


@pytest.mark.parametrize("keepbits", [6, 12])
def test_rounding_to_save_space(globe, tmp_path, keepbits):
    store = prepare(
        tmp_path / "s.zarr", Example, (46, 72, 1, 4), log=quiet, keepbits=keepbits
    )
    exact, rounded = globe.data[:], store.data[:]
    assert not np.array_equal(exact, rounded)
    # (almost: the smallest floats, below 1e-37, have fewer digits)
    limit = np.abs(exact.astype("f8")) * 2.0 ** -(keepbits + 1) + 1e-37
    error = np.abs(rounded.astype("f8") - exact) <= limit
    assert error.all()
    size = [sum(f.stat().st_size for f in s.path.rglob("0")) for s in (store, globe)]
    assert size[0] < 0.8 * size[1]


def test_other_settings_in_the_same_folder(globe, tmp_path):
    track.track(globe, run_for(globe), tmp_path / "run", log=quiet)
    with pytest.raises(ValueError, match="other settings"):
        track.track(globe, run_for(globe, kvf=1), tmp_path / "run", log=quiet)
    with pytest.raises(ValueError, match="other settings"):
        prepare(globe.path, Example, (46, 72, 1, 4, 2), log=quiet, per_piece=5)


def test_two_runs_in_one_folder(globe, tmp_path):
    run = run_for(globe)
    results = track.Results.create(tmp_path / "run", globe, run)
    with results.lock(), pytest.raises(RuntimeError, match="Another run"):
        track.track(globe, run, tmp_path / "run", log=quiet)


# Physics and the rest -------------------------------------------------------------------
@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_water_balance(globe, tmp_path, direction):
    run = run_for(globe, direction, [(-180, -60, 180, 60)])
    balance = track.track(globe, run, tmp_path / "run", log=quiet).balance()
    into = balance[track.TOTALS[direction][0]] + balance["gains"]
    names = {"p_track_upper", "p_track_lower", "e_track", "losses", "still in the air"}
    out = sum(balance[n] for n in names & set(balance))
    assert into > 0
    assert out == pytest.approx(into, rel=1e-6)


def test_vertical_flux_without_wind():
    """If the storage doesn't change, evaporation has to be divided over both layers in
    proportion to their storage, so part of it goes up. Rain comes from both layers in
    that proportion already, so it needs no vertical flux."""
    upper, lower, evaporation = 5.0, 15.0, 1e-4
    data = np.zeros((8, 4, 8), "f4")
    data[kernel.S], data[kernel.S + 1] = upper, lower
    area, dx, dy = np.ones(4), np.ones(4), 1.0
    work = kernel.Work(4, 8)
    for rain, evap, expected in [
        (0, evaporation, -evaporation * upper / (upper + lower)),
        (1e-3, 0, 0),
    ]:
        data[kernel.P], data[kernel.E] = rain, evap
        now = (data, data, 0.0)
        kernel.winds(work, now, now, now, area, dx, dy, 600, 3, 1, True, False)
        np.testing.assert_allclose(work.fz[:, 1:-1], expected, rtol=1e-6, atol=1e-12)


def test_no_wind_at_all(globe, tmp_path):
    """Division by zero in main."""
    store = Store.create(
        tmp_path / "s.zarr", globe.lat, globe.lon, globe.times, globe.calendar
    )
    data = globe.data[:]
    data[:, : kernel.S] = 0
    for number in range(store.n_pieces):
        steps = store.piece(number)
        store.write(number, data[steps.start : steps.stop])
    results = track.track(store, run_for(store), tmp_path / "run", log=quiet)
    assert results.problems() == []
    # without wind, water only comes from the box itself
    outside = ~mask((-10, 36, 30, 60), store).astype(bool)
    e_track = results.group["e_track"][:, 0]
    assert e_track.max() > 0 and (e_track[:, outside] == 0).all()


def test_periods_add_up(globe, tmp_path):
    """With a tail until the end, the sum is the whole run, except where water hits the
    limit; without a tail it is not."""
    run = run_for(globe)
    whole = track.track(globe, run, tmp_path / "whole", log=quiet).group["e_track"][:]
    day = 86400
    errors = []
    for tail in (4 * day, 0):
        total, leftover = periods.track_periods(
            globe.path, run, tmp_path / str(tail), day, tail, 2, log=quiet
        )
        errors.append(np.abs(total.group["e_track"][:] - whole).max() / whole.max())
        assert leftover.any() == (tail == 0)
        tagged = total.group["tagged_precip"][:].sum()
        assert tagged > 0
    assert errors[0] < 1e-3 < errors[1]


def test_cells_that_are_not_square():
    """The areas should add up to the surface of the earth."""
    lat, lon = np.linspace(89.375, -89.375, 144), np.arange(0.9375, 360, 1.875) - 180
    area, dx, dy = grid.cell_sizes(lat, lon)
    earth = 4 * np.pi * grid.EARTH_RADIUS**2
    assert area.sum() * len(lon) == pytest.approx(earth, rel=1e-9)
    # main is 50 % off
    assert grid.cell_sizes_of_main(lat, lon)[0].sum() * len(lon) > 1.4 * earth


def test_calendars():
    assert clock.seconds("2001-03-01", "360_day") - clock.seconds(
        "2001-02-30", "360_day"
    ) == clock.length("1D")
    assert clock.seconds("2000-03-01", "noleap") - clock.seconds(
        "2000-02-28", "noleap"
    ) == clock.length("24h")
    assert clock.text(clock.seconds("2001-02-30T06:00", "360_day"), "360_day") == (
        "2001-02-30T06:00"
    )


def test_other_grids():
    """Longitudes from 0 to 360 and wind on another grid."""
    lat, lon = np.linspace(-88, 88, 45), np.arange(2.5, 360, 5)
    tidy = sources.Tidy(lat, lon)
    field = lambda y, x: np.cos(np.radians(y))[:, None] * np.sin(
        np.radians(x)
    )  # noqa: E731
    np.testing.assert_allclose(
        tidy(field(lat, lon)), field(tidy.lat, tidy.lon), atol=1e-9
    )
    other = sources.Tidy(np.linspace(-90, 90, 46), np.arange(0, 360, 5))
    moved = sources.regridder(other, tidy)(field(other.lat, other.lon))
    np.testing.assert_allclose(moved, field(tidy.lat, tidy.lon), atol=3e-3)


def test_demo_run_is_the_same_everywhere(tmp_path):
    store = prepare(tmp_path / "s.zarr", Example, (31, 48, 6, 3), log=quiet)
    run = demo.make_run(store)
    assert [t.name for t in run.tracers] == list(demo.BOXES)
    assert run.fingerprint(store) == demo.make_run(Store(store.path)).fingerprint(store)
