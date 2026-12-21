"""Find CMIP7 UKESM1-3-LL esm-hist files via the ESGF-NG STAC API, read a time/space subset over HTTP byte ranges."""

import json
import os
import sys
import time
import urllib.parse
import urllib.request

import cftime
import xarray as xr

outdir = sys.argv[1]
S = "https://api.stac.esgf.ceda.ac.uk/search"
base = "\"cmip7:source_id\"='UKESM1-3-LL' AND \"cmip7:experiment_id\"='esm-hist' AND \"cmip7:variant_label\"='r3i1p1f1'"
t0 = cftime.Datetime360Day(2021, 7, 12, 0)
t1 = cftime.Datetime360Day(2021, 7, 15, 0)
d0 = cftime.Datetime360Day(2021, 7, 11, 0)
d1 = cftime.Datetime360Day(2021, 7, 15, 0)
wanted = {
    "hus_tpt-al-hxy-u": (t0, t1),
    "ua_tpt-al-hxy-u": (t0, t1),
    "va_tpt-al-hxy-u": (t0, t1),
    "ta_tpt-al-hxy-u": (t0, t1),
    "ps_tpt-u-hxy-u": (t0, t1),
    "pr_tavg-u-hxy-u": (d0, d1),
    "hfls_tavg-u-hxy-u": (d0, d1),
}
tot = 0

for bvn, (a, b) in wanted.items():
    if os.path.exists(f"{outdir}/{bvn}.nc"):
        continue
    q = urllib.parse.urlencode(
        {
            "collections": "CMIP7",
            "limit": "10",
            "filter-lang": "cql2-text",
            "filter": base + f" AND \"cmip7:variable_branded_name\"='{bvn}'",
        }
    )
    feats = json.load(urllib.request.urlopen(S + "?" + q, timeout=180))["features"]
    feats = [f for f in feats if f["properties"]["cmip7:frequency"] in ("6hr", "day")]
    assets = feats[0]["assets"]

    def covers(k):
        r = k.rsplit("_", 1)[-1].split(".")[0].split("-")
        return int(r[0][:4]) <= 2021 and int(r[1][:8]) > 20210715

    href = next(x["href"] for k, x in assets.items() if covers(k))
    print(bvn, feats[0]["id"].split(".")[-1], href.rsplit("/", 1)[-1])
    ds = xr.open_dataset(
        href + "#mode=bytes",
        engine="netcdf4",
        decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
        chunks={},
    )
    v = bvn.split("_")[0]
    da = ds[v]
    print(
        "   chunks",
        ds[v].encoding.get("chunksizes"),
        "time attrs",
        ds.time.attrs.get("calendar"),
        ds.time.values[:2],
    )
    sel = ds.sel(time=slice(a, b))
    keep = [v] + [c for c in ("orog", "b", "lev_bnds", "b_bnds") if c in ds]
    sel = sel[keep]
    sel = (
        sel.assign_coords(lon=((sel.lon + 180) % 360) - 180)
        .sortby("lon")
        .sel(lat=slice(25, 65), lon=slice(-55, 35))
    )
    tt = time.time()
    sel.load()
    dt = time.time() - tt
    n = sel.sizes["time"]
    tot += n
    print(
        f"   {n} steps in {dt:.1f}s, shape {sel[v].shape}, units {sel[v].attrs.get('units')}, cell_methods {sel[v].attrs.get('cell_methods')}"
    )
    sel.to_netcdf(f"{outdir}/{bvn}.nc")
