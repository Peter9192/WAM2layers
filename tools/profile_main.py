"""Run `main` on the copy of ARCO-ERA5 in data/arco, and split its time in parts.

    <python with main> tools/profile_main.py preprocess|track <config>

With FLOAT_LEVELS=1, the pressure levels are not integers, which is a bug in main that cuts
off the decimals of the surface pressure.
"""

import collections
import functools
import resource
import sys
import threading
import time

import psutil
import xarray as xr

import wam2layers

print(wam2layers.__file__)
from wam2layers.config import Config
from wam2layers.preprocessing import arco, shared
from wam2layers.tracking import backtrack as bt
from wam2layers.tracking import forwardtrack as fw
from wam2layers.tracking import io

mode, cfg = sys.argv[1:3]
T = collections.Counter()
N = collections.Counter()
stack = []


def timed(mod, name, label):
    f = getattr(mod, name)

    @functools.wraps(f)
    def g(*a, **k):
        t = time.perf_counter()
        stack.append(0.0)
        try:
            return f(*a, **k)
        finally:
            d = time.perf_counter() - t
            inner = stack.pop()
            T[label] += d - inner
            N[label] += 1
            if stack:
                stack[-1] += d

    setattr(mod, name, g)


def local():
    d = xr.open_zarr("data/arco", chunks=None, use_cftime=True)[arco.REQUIRED_VARS]
    return d.sel(time=slice(d.attrs["valid_time_start"], d.attrs["valid_time_stop"]))


arco.open_arco_pl = functools.cache(local)
import os

if os.environ.get("FLOAT_LEVELS"):
    _get = shared.get_input_data

    def floats(*a, **k):
        data, attrs = _get(*a, **k)
        data["level"] = data["level"].astype("f8")
        return data, attrs

    shared.get_input_data = floats
t0 = time.perf_counter()
if mode == "preprocess":
    timed(shared, "get_input_data", "read raw (37 levels)")
    timed(shared, "extend_pressurelevels", "levels: extend+sort")
    timed(shared, "interp_dp_midpoints", "levels: midpoints")
    timed(shared, "mask_below_surface_data", "levels: mask")
    timed(xr.Dataset, "to_netcdf", "write")
    timed(shared, "append_to_netcdf", "write")
    shared.prep_experiment(cfg, "ARCO")
else:
    m = bt if Config.from_yaml(cfg).tracking_direction == "backward" else fw
    timed(io, "_load_slice_with_cache", "read")
    timed(io, "load_slice", "copy")
    timed(m, "load_data", "interpolate")
    timed(m, "stabilize_fluxes", "step: stabilize")
    timed(m, "calculate_fz", "step: vertical flux")
    timed(m, "backtrack" if m is bt else "forwardtrack", "step: track")
    timed(m, "write_output", "write")
    m.run_experiment(cfg)
tot = time.perf_counter() - t0
print(
    f"TOTAL {tot:.1f} s, max rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB"
)
for k, v in T.most_common():
    print(f"  {k:25}{v:8.2f} s {N[k]:6d} calls {v/N[k]:8.3f} s each")
print(f"  {'other':25}{tot-sum(T.values()):8.2f} s")
