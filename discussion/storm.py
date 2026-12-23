"""The storm case of five-packages, on this model. It reaches the limits that our tests miss.

python discussion/storm.py <folder of five-packages>
"""

import contextlib
import io
import sys

import numpy as np
import xarray as xr

import wam2layers as model

# The made-up world of five-packages/tests/test_tracking.py, without the date line
random = np.random.default_rng(0)
scales = {
    "fx_upper": (-100, 300),
    "fx_lower": (-100, 200),
    "fy_upper": (-100, 100),
    "fy_lower": (-100, 100),
    "s_upper": (5, 15),
    "s_lower": (5, 15),
    "evap": (0, 1e-4),
    "precip": (0, 1e-4),
}
world = xr.Dataset(
    {
        name: (("time", "latitude", "longitude"), random.uniform(*r, (4, 17, 36)).astype("f4"))
        for name, r in scales.items()
    },
    {
        "time": xr.date_range("2020-01-01", periods=4, freq="6h"),
        "latitude": np.arange(80.0, -81, -10),
        "longitude": np.arange(-180.0, 180, 10),
    },
)
for name in ("fx_upper", "fy_upper", "fx_lower", "fy_lower", "evap", "precip"):
    world[name] *= 50
storm = world.isel(longitude=slice(2, None))
region = ((abs(storm.latitude) <= 30) & (storm.longitude >= 150) & (storm.longitude <= 178)) * 1.0


def largest_difference(direction):
    with contextlib.redirect_stdout(io.StringIO()):
        outputs = list(model.track(storm, region, direction, 1800, output_frequency="6h"))
    result = xr.concat(outputs, "time").sortby("time")
    file = f"{sys.argv[1]}/tests/test_data/verify_output/storm_{direction}.nc"
    expected = xr.open_dataset(file, decode_times=False)
    order = expected.time.values.argsort()
    return max(
        np.abs(result[n].values - expected[n].values[order]).max()
        / np.abs(expected[n]).max().item()
        for n in result.data_vars
    )


def report(name):
    print(
        f"{name}: " + ", ".join(f"{d} {largest_difference(d):.0e}" for d in ("backward", "forward"))
    )


report("as it is")
clip, keep = np.clip, model.keep_in_bounds
np.clip = lambda x, *limits: x
report("no limit on the vertical flux")
np.clip = clip


def no_exchange(s_track, s, edge):
    edges = np.where(edge, s_track.sum(axis=0), 0)
    s_track = np.where(edge, 0, s_track)
    gained = np.maximum(-s_track, 0).sum(axis=0)
    s_track = np.maximum(s_track, 0)
    return np.minimum(s_track, s), edges, np.maximum(s_track - s, 0).sum(axis=0), gained


model.keep_in_bounds = no_exchange
report("excess stays in its layer")
