"""How often does reading ERA5 from 4TU over OPeNDAP fail: plain xarray, or our own reader?

    uv run python discussion/opendap.py 2010-02-01

Fourteen days, the domain of notebook 1. Both readers ask once, each day in a new process, and take
turns in going first. Our reader says what was wrong with an answer. If both have an answer, the
values are compared.

Results, 23 December 2026. From 2010-02-01: xarray failed for 1 of 14 days, 28 of 112 single
requests of ours were cut off, and all 82 variables that both had were equal. From 2021-07-01,
with an earlier version of this script (xarray always first, values not compared):
2 of 14 days, and 44 of 112.
"""

import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import checks, data

NAMES = list(checks.NEEDED)
LAT, LON = slice(30, 91), slice(260, 421)  # 60 to 30 N, 50 W to 30 E
SHAPE = (24, 61, 161)


def with_xarray(url, path):
    code = f"""import xarray as xr
ds = xr.open_dataset({url!r})[{NAMES}].isel(latitude=slice(30, 91), longitude=slice(260, 421))
xr.Dataset({{n: (ds[n].dims, ds[n].values) for n in ds}}).to_netcdf({str(path)!r})"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    return "good" if run.returncode == 0 else run.stderr.strip().splitlines()[-1]


def with_ours(url, name):
    part = f"{name}.{name}[0:23][30:90][260:420]"
    try:
        with urlopen(f"{url}.dods?{data.quote(part)}", timeout=60) as answer:
            content = answer.read()
    except HTTPError as error:
        return f"HTTP {error.code}", None
    except OSError as error:
        return type(error).__name__, None
    numbers = content.partition(b"\nData:\n")[2]
    if len(numbers) != 8 + 4 * np.prod(SHAPE):
        return "empty" if not content else f"{len(content)} bytes", None
    return "good", np.frombuffer(numbers[8:], ">f4").reshape(SHAPE)


if __name__ == "__main__":
    for turn, day in enumerate(pd.date_range(sys.argv[1], periods=14)):
        url = f"{data.SERVER}/dodsC/{data.DATASET}/{day:%Y-%m-%d}_fluxes_storages.nc"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "day.nc"
            if turn % 2:
                theirs = with_xarray(url, path)
            ours = {name: with_ours(url, name) for name in NAMES}
            if not turn % 2:
                theirs = with_xarray(url, path)
            differs = "-"
            if theirs == "good":
                with xr.open_dataset(path) as ds:
                    both = [n for n in NAMES if ours[n][1] is not None]
                    differs = sum(not np.array_equal(ds[n].values, ours[n][1]) for n in both)
                    differs = f"{differs} of {len(both)} variables differ"
        print(
            f"{day:%d %b}  {'xarray' if turn % 2 else 'ours'} first | xarray: {theirs[:40]} |",
            dict(Counter(status for status, _ in ours.values())), "|", differs, flush=True,
        )  # fmt: skip
