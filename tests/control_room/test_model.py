"""Does the model on the graphics card give the same numbers as the Python model?

The Python model is used as it is. Where it has a known bug, the test repairs that first, and
says so.
"""

import re
from pathlib import Path

import cftime
import numpy as np
import pytest
import xarray as xr
import yaml
from browser import run_model, serve

from wam2layers.control_room.case import STATE_CHANNELS
from wam2layers.tracking import backtrack, core, forwardtrack
from wam2layers.utils.grid import get_grid_info

DEMO = Path("demo")
DATA = Path("tests/test_data/verify_output")
NLAT, NLON = 14, 18


# ------------------------------------------------------------------ helpers


def make_config(folder, **changes):
    """Config for the made-up cases."""
    config = {
        "preprocessed_data_folder": str(folder / "data"),
        "output_folder": str(folder / "output"),
        "filename_template": "unused",
        "level_type": "model_levels",
        "levels": [137],
        "tracking_direction": "backward",
        "tagging_region": [-179, -80, 179, 80],
        "input_frequency": "1h",
        "output_frequency": "1D",
        "timestep": 600,
        "periodic_boundary": False,
        "restart": False,
        "kvf": 3,
    }
    for name in ("preprocess", "tracking", "tagging"):
        config[f"{name}_start_date"] = "2001-01-01T00:00"
        config[f"{name}_end_date"] = "2001-01-01T08:00"
    path = folder / "made-up.yaml"
    path.write_text(yaml.safe_dump(config | changes))
    return path


def make_data(folder, change=None, wind=120.0, spacing=2.0, west=-20.0, seed=1):
    """Made-up input that is much wilder than the weather.

    The storages jump from hour to hour, and the wind is so strong that the model has to use
    all its limits.
    """
    random = np.random.default_rng(seed)
    shape = (9, NLAT, NLON)

    def noise(low, high):
        return random.uniform(low, high, shape).astype("f4")

    fields = {
        "s_upper": noise(0.5, 20),
        "s_lower": noise(0.5, 20),
        "fx_upper": noise(-wind, wind) * 10,
        "fy_upper": noise(-wind, wind) * 10,
        "fx_lower": noise(-wind, wind) * 10,
        "fy_lower": noise(-wind, wind) * 10,
        "evap": noise(0, 6e-3),
        "precip": noise(0, 4e-3),
    }
    ds = xr.Dataset(
        {
            name: (("time", "latitude", "longitude"), values)
            for name, values in fields.items()
        },
        coords={
            "time": xr.date_range("2001-01-01", periods=9, freq="1h", use_cftime=True),
            "latitude": (("latitude",), (30 - spacing * np.arange(NLAT)).astype("f4")),
            "longitude": (
                ("longitude",),
                (west + spacing * np.arange(NLON)).astype("f4"),
            ),
        },
    )
    if change:
        ds = change(ds)
    (folder / "data").mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(folder / "data" / "2001-01-01_fluxes_storages.nc")
    return ds


def run_python(config_file):
    """Run the Python model, and return all its output added up (states: the last one)."""
    config = yaml.safe_load(Path(config_file).read_text())
    backward = config["tracking_direction"] == "backward"
    (backtrack if backward else forwardtrack).run_experiment(config_file)
    files = sorted(Path(config["output_folder"]).glob("*track_*.nc"), reverse=backward)
    total = None
    for path in files:
        with xr.open_dataset(path) as ds:
            ds = ds.isel(time=0, drop=True).load()
        if total is not None:
            for name in ds.data_vars:
                if "restart" not in name and "bnds" not in name:
                    ds[name] = ds[name] + total[name]
        total = ds
    return total


def by_name(state, direction, shape):
    images = np.frombuffer(state, "<f4").reshape(2, *shape, 4)
    return {
        name: images[i, ..., channel]
        for i, names in enumerate(STATE_CHANNELS[direction])
        for channel, name in enumerate(names)
        if name
    }


def run_browser(page, config_file, **settings):
    direction = yaml.safe_load(Path(config_file).read_text())["tracking_direction"]
    with serve(config_file) as (server, url):
        result = run_model(page, url, Path(config_file).stem, **settings)
        (case,) = server.RequestHandlerClass.keywords["cases"].values()
    return by_name(result["states"][-1], direction, case.shape), result


def differences(expected, actual):
    """The largest difference of each variable, as a fraction of its largest value."""
    out = {}
    for name, values in actual.items():
        reference = expected[name].values
        largest = np.abs(reference).max()
        out[name] = np.abs(values - reference).max() / (largest if largest > 0 else 1)
    return out


def assert_same(expected, actual, tolerance=1e-5):
    found = differences(expected, actual)
    # `not <=` instead of `>`, so that NaN also counts as different
    assert not {k: v for k, v in found.items() if not v <= tolerance}


def use_folder(config_file, folder):
    """A copy of a config that writes its output somewhere else."""
    config = yaml.safe_load(Path(config_file).read_text())
    config["output_folder"] = str(folder / "output")
    path = folder / Path(config_file).name
    path.write_text(yaml.safe_dump(config))
    return path


# ------------------------------------------------------------------ real cases


@pytest.mark.parametrize("name", ["2-rhine", "3-west-africa"])
def test_real_case(page, tmp_path, name):
    config = use_folder(DEMO / f"{name}.yaml", tmp_path)
    actual, _ = run_browser(page, config)
    assert_same(run_python(config), actual, 2e-6)


def test_stored_reference(page):
    """The reference files of the regression tests. They were made with input that was
    preprocessed again, which differs a little from the stored input. That matters for the
    very small losses at the edge of the Rhine case, so those are left out here."""
    with serve(DEMO / "2-rhine.yaml") as (_, url):
        result = run_model(page, url, "2-rhine", steps=[30])  # 18:00
    actual = by_name(result["states"][0], "backward", (41, 41))
    actual.pop("losses")
    with xr.open_dataset(DATA / "backtrack_2022-08-31T18-00.nc") as expected:
        assert_same(expected.isel(time=0), actual)


def test_simplified_eiffel(page, tmp_path, monkeypatch):
    """This input has places without any wind, because it is rounded. Python divides by zero
    there, so give it a tiny bit of wind."""
    no_calm(monkeypatch)
    config = use_folder(DEMO / "1-eiffel-light.yaml", tmp_path)
    actual, _ = run_browser(page, config)
    assert_same(run_python(config), actual)


# ------------------------------------------------------------------ made-up cases


def no_calm(monkeypatch):
    """Repair of a known bug: exactly zero wind in Python gives NaN."""
    for module in (backtrack, forwardtrack):
        original = core.stabilize_fluxes

        def stabilize(F, *args):
            for level in ("upper", "lower"):
                calm = (F["fx_" + level] == 0) & (F["fy_" + level] == 0)
                F["fx_" + level] = F["fx_" + level].where(~calm, 1e-20)
            original(F, *args)

        monkeypatch.setattr(module, "stabilize_fluxes", stabilize)


@pytest.mark.parametrize("direction", ["backward", "forward"])
def test_wild_weather(page, tmp_path, direction):
    make_data(tmp_path)
    config = make_config(tmp_path, tracking_direction=direction)
    expected = run_python(config)
    # Without this, the test would not say anything about the limits
    inside = expected["losses"].values[1:-1, 1:-1]
    assert expected["gains"].max() > 0.1 and inside.max() > 0.1
    actual, result = run_browser(page, config)
    assert_same(expected, actual)
    end = result["balance"][-1]
    parts = end["found"] + end["upper"] + end["lower"] + end["lost"]
    assert parts == pytest.approx(end["tagged"] + end["gained"], rel=1e-5)


# What to break, and the line to replace. Each of them must make the wild case fail.
# One limit is not here: a tracked fraction above one can't happen, because the previous step
# has limited the tracked water to the same storage already.
BREAKS = {
    "no limit on the vertical flux": ("min(abs(fz), most)", "abs(fz)"),
    "excess water is not moved to the other layer": ("s = s - excess + excess.yx;", ""),
    "excess water disappears": ("s = s - excess + excess.yx;", "s = s - excess;"),
    "no limit on the horizontal flux": ("min(size, 1. / 2. * size / total * water)", "size"),
    "negative water is kept": ("s = max(s, 0.);", ""),
    "too much water is kept": ("s = min(s, waterTo);", ""),
    "no mixing": ("uKvf * abs(down) * (f.x - f.y)", "0."),
    "nothing leaves over the edge": ("s = vec2(0.);\n  }", "}"),
    "wind from the wrong side": ("y -= v * mix(fraction(n), here,", "y -= v * mix(here, fraction(n),"),
    "layers swapped": ("found.x += leaves.y * uDt;", "found.x += leaves.x * uDt;"),
}  # fmt: skip


@pytest.mark.parametrize("name", BREAKS)
def test_broken_model_is_noticed(page, tmp_path, name):
    make_data(tmp_path)
    config = make_config(tmp_path)
    old, new = BREAKS[name]
    source = Path("src/wam2layers/control_room/static/js/model-shaders.js").read_text()
    assert source.count(old) == 1
    page.route(
        re.compile("model-shaders.js"),
        lambda route: route.fulfill(
            body=source.replace(old, new), content_type="text/javascript"
        ),
    )
    actual, _ = run_browser(page, config)
    with pytest.raises(AssertionError):
        assert_same(run_python(config), actual)


@pytest.mark.parametrize("direction", ["backward", "forward"])
def test_no_wind(page, tmp_path, monkeypatch, direction):
    def calm(ds):
        for name in ("fx_upper", "fy_upper", "fx_lower", "fy_lower"):
            ds[name][:, 4:9, 5:11] = 0
        return ds

    make_data(tmp_path, calm)
    config = make_config(tmp_path, tracking_direction=direction)
    assert np.isnan(run_python(config)["s_track_lower_restart"]).any()  # the known bug
    no_calm(monkeypatch)
    actual, _ = run_browser(page, config)
    assert_same(run_python(config), actual)


@pytest.mark.parametrize("direction", ["backward", "forward"])
def test_periodic(page, tmp_path, monkeypatch, direction):
    """Python gets the vertical flux at the first and last longitude wrong: repair it."""

    def divergence(fx, fy):
        fx = fx.values
        ddx = (np.roll(fx, -1, axis=-1) - np.roll(fx, 1, axis=-1)) / 2
        return ddx - np.gradient(fy, axis=-2)

    make_data(tmp_path, spacing=360 / NLON, west=-180.0, change=_keep_latitudes)
    config = make_config(tmp_path, tracking_direction=direction, periodic_boundary=True)
    actual, _ = run_browser(page, config)
    with pytest.raises(AssertionError):  # so the edge matters in this case
        assert_same(run_python(config), actual)
    monkeypatch.setattr(core, "divergence", divergence)
    assert_same(run_python(config), actual)


def _keep_latitudes(ds):
    # The model derives the area from the longitudes, so the spacing must be the same.
    # 14 rows of 20 degrees don't fit on a globe: use those that do.
    lat = 70 - 20 * np.arange(8)
    return ds.isel(latitude=slice(0, 8)).assign_coords(latitude=lat.astype("f4"))


def test_corrected_vertical_flux(page, tmp_path, monkeypatch):
    """Rain and evaporation are per m2, so they should not be divided by the area."""
    original = core.calculate_fz

    def corrected(F, *args):
        area = get_grid_info(F)[0][:, None]
        F = F.assign(precip=F.precip * area, evap=F.evap * area)
        return original(F, *args)

    make_data(tmp_path, wind=5)
    config = make_config(tmp_path)
    actual, _ = run_browser(page, config, correctFz=True)
    with pytest.raises(AssertionError):
        assert_same(run_python(config), actual)
    monkeypatch.setattr(backtrack, "calculate_fz", corrected)
    # The gains are small here, and a difference of large numbers: 1.2e-5 on an NVIDIA card
    assert_same(run_python(config), actual, 3e-5)


def test_time_step_across_input_times(page, tmp_path):
    """Steps of 8 minutes don't end at each hour, and the run doesn't start at one."""
    make_data(tmp_path)
    config = make_config(
        tmp_path,
        timestep=480,
        tracking_start_date="2001-01-01T01:30",
        tracking_end_date="2001-01-01T06:50",
        tagging_start_date="2001-01-01T04:00",
    )
    actual, result = run_browser(page, config)
    assert result["steps"] == 40
    assert_same(run_python(config), actual)


# ------------------------------------------------------------------ going back in time


def test_rewind_gives_the_same_numbers(page):
    """States on the way back must be equal in every bit to those on the way there."""
    steps = [138, 97, 96, 11, 0, 11, 96, 97, 138]
    with serve(DEMO / "2-rhine.yaml") as (_, url):
        states = run_model(page, url, "2-rhine", steps)["states"]
        fresh = run_model(page, url, "2-rhine", [11, 97, 138])["states"]
    assert states == states[::-1]
    assert [states[3], states[1], states[0]] == fresh
    assert len(set(states)) == 5  # so that it isn't always the same state


def test_calendar_and_labels(tmp_path):
    from wam2layers.control_room.case import Case

    make_data(tmp_path)
    case = Case(make_config(tmp_path))
    assert isinstance(case.times[0], cftime.DatetimeGregorian)
    meta = case.meta()
    assert meta["slices"][0] == "2001-01-01 00:00" and len(meta["slices"]) == 9
