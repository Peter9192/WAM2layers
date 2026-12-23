"""Copy a few time steps of a public Zarr store to disk, byte for byte.

    python tools/mirror.py arco    data/arco    2021-07-14T00 2021-07-14T12
    python tools/mirror.py era5-1p5deg-1h data/era5-1p5deg 2021-07-01T00 2021-07-12T23
    python tools/mirror.py era5-5p6deg-6h data/era5-5p6deg 2021-01-01T00 2021-12-31T18
    python -c "import sys; sys.path.append('tools'); import mirror; mirror.cmip('r2i1p1f3', 'data/cmip', 84)"

Only the chunks for the requested times are copied, so any program that can read the
original can read the copy (including `main`, for a fair comparison). Beware: chunks that
were not copied read as missing values *without an error*. That is how Zarr works.

The size of all downloads is added to data/downloads.csv.
"""

import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cftime
import gcsfs

ARCO = "gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
WB2 = "weatherbench2/datasets/era5/"
STORES = {
    "arco": ARCO,
    "era5-1p5deg-1h": WB2
    + "1959-2023_01_10-1h-240x121_equiangular_with_poles_conservative.zarr",
    "era5-5p6deg-6h": WB2 + "1959-2023_01_10-6h-64x32_equiangular_conservative.zarr",
}
LEVELS = ["specific_humidity", "u_component_of_wind", "v_component_of_wind"]
SURFACE = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "surface_pressure",
    "2m_dewpoint_temperature",
    "total_column_water",
]
VARIABLES = {
    # main also asks for the 2m temperature, although it doesn't use it
    "arco": LEVELS + SURFACE + ["2m_temperature", "total_precipitation", "evaporation"],
    "era5-1p5deg-1h": LEVELS
    + SURFACE
    + ["total_precipitation", "mean_surface_latent_heat_flux"],
    "era5-5p6deg-6h": LEVELS
    + SURFACE
    + ["total_precipitation_6hr", "mean_surface_latent_heat_flux"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", choices=STORES)
    parser.add_argument("target", type=Path)
    parser.add_argument("start")
    parser.add_argument("end", help="inclusive")
    parser.add_argument("--max-gb", type=float, default=5.0)
    args = parser.parse_args()

    root = STORES[args.store]
    fs = gcsfs.GCSFileSystem(token="anon")
    meta = json.loads(fs.cat(f"{root}/.zmetadata"))
    arrays = {
        k.removesuffix("/.zarray"): v
        for k, v in meta["metadata"].items()
        if k.endswith("/.zarray")
    }
    coords = [name for name, a in arrays.items() if len(a["shape"]) == 1]
    keep = VARIABLES[args.store] + coords
    meta["metadata"] = {
        k: v
        for k, v in meta["metadata"].items()
        if "/" not in k or k.rsplit("/", 1)[0] in keep
    }
    args.target.mkdir(parents=True, exist_ok=True)
    (args.target / ".zmetadata").write_text(json.dumps(meta))
    for key, value in meta["metadata"].items():
        path = args.target / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    # Position of the times, from the units ("hours since ..."); all stores are regular
    import xarray as xr

    fetch(
        fs, root, args.target, [f"{c}/{i}" for c in coords for i in chunks(arrays[c])]
    )
    raw = xr.open_zarr(args.target, chunks=None, decode_times=False)["time"]
    first, last = (
        cftime.date2num(
            cftime.datetime.strptime(t, "%Y-%m-%dT%H", "proleptic_gregorian"),
            raw.units,
            "proleptic_gregorian",
        )
        for t in (args.start, args.end)
    )
    i0, i1 = (raw.get_index("time").get_loc(t) for t in (first, last))

    keys = []
    for name in VARIABLES[args.store]:
        size = arrays[name]["chunks"]
        assert size[1:] == arrays[name]["shape"][1:], "one chunk per time expected"
        for i in range(i0 // size[0], i1 // size[0] + 1):
            keys.append(f"{name}/{i}" + ".0" * (len(size) - 1))
    keys = [k for k in keys if not (args.target / k).exists()]
    with ThreadPoolExecutor(16) as pool:
        total = sum(pool.map(lambda k: fs.size(f"{root}/{k}"), keys)) / 1e9
    print(f"{len(keys)} chunks, {total:.2f} GB to download")
    if total > args.max_gb:
        raise SystemExit("More than --max-gb, stopped")
    t0 = time.time()
    fetch(fs, root, args.target, keys)
    seconds = time.time() - t0
    log = Path("data/downloads.csv")
    log.parent.mkdir(exist_ok=True)
    with log.open("a") as f:
        csv.writer(f).writerow(
            [args.store, args.start, args.end, f"{total:.3f}", f"{seconds:.0f}"]
        )
    print(
        f"{total:.2f} GB in {seconds:.0f} s ({total * 8000 / max(seconds, 1):.0f} Mbit/s)"
    )


def cmip(member, target, days, model="MOHC/HadGEM3-GC31-LL"):
    """Copy the first days (from 1850) of one member of a climate model ensemble."""
    fs = gcsfs.GCSFileSystem(token="anon")
    tables = {"day": ["hus", "ua", "va", "huss", "uas", "vas", "pr", "hfls"]}
    tables["CFday"] = ["ps"]
    total, t0 = 0.0, time.time()
    for table, names in tables.items():
        for name in names:
            folder = f"cmip6/CMIP6/CMIP/{model}/historical/{member}/{table}/{name}"
            root = fs.ls(fs.ls(folder)[0])[-1]
            to = Path(target) / member / name
            meta = json.loads(fs.cat(f"{root}/.zmetadata"))
            keys = []
            for key, value in meta["metadata"].items():
                (to / key).parent.mkdir(parents=True, exist_ok=True)
                (to / key).write_text(json.dumps(value))
                if key.endswith("/.zarray") and "bnds" not in key:
                    array = key.removesuffix("/.zarray")
                    zeros = ".0" * (len(value["shape"]) - 1)
                    if array == name:
                        n = -(-days // value["chunks"][0])
                    else:
                        n = len(chunks(value)) if value["shape"] else 1
                    keys += [f"{array}/{i}{zeros}" for i in range(n)]
            (to / ".zmetadata").write_text(json.dumps(meta))
            total += sum(fs.size(f"{root}/{k}") for k in keys) / 1e9
            fetch(fs, root, to, keys)
    with Path("data/downloads.csv").open("a") as f:
        csv.writer(f).writerow(
            [
                f"cmip {model} {member}",
                0,
                days,
                f"{total:.3f}",
                f"{time.time() - t0:.0f}",
            ]
        )
    print(f"{member}: {total:.2f} GB")


def chunks(array):
    return range(-(-array["shape"][0] // array["chunks"][0]))


def fetch(fs, root, target, keys, workers=6):
    def one(key):
        path = target / key
        if path.exists():
            return
        partial = path.with_name(path.name + ".partial")
        fs.get_file(f"{root}/{key}", str(partial))
        partial.rename(path)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, keys))


if __name__ == "__main__":
    main()
