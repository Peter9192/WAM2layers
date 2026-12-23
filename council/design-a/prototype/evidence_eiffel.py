"""Eiffel, 14 days: how far may missing water come from? Run with heavy.sh.
Usage: evidence_eiffel.py <folder with the output of base> <reach in km> ... ("ignore" is explained in A.md)"""
import glob, sys, time, warnings
import numpy as np
import xarray as xr
from wings import *

warnings.filterwarnings("ignore")
E = str(BASE.parent / "_shared/reference-eiffel")
w = two_layers(sorted(glob.glob(E + "/preprocessed_data/*.nc"))).sel(time=slice("2021-07-01", "2021-07-15T00"))
r = xr.open_dataarray(E + "/region-eiffel.nc").drop_vars("time", errors="ignore")
r = r.reindex(latitude=w.latitude, longitude=w.longitude, method="nearest", tolerance=.01).fillna(0)
tag, box = r * (w.time >= np.datetime64("2021-07-13")), region([0, 45, 8, 50], w)
ref = xr.open_mfdataset(sys.argv[1] + "/*.nc").e_track
ref = ref.sum([d for d in ref.dims if d not in ("latitude", "longitude")]).load()
for reach in sys.argv[2:]:
    normal = model.Grid.matrix
    if reach == "ignore":  # leave the unexplained water out of the table, as if it isn't there
        model.Grid.matrix = lambda self, moved: normal(self, [m._replace(kg=0 * m.kg) if m.process == "unexplained" else m for m in moved])
    f, begin = Flow(w, reach=0 if reach == "ignore" else float(reach) * 1e3), time.time()
    o = f.track(rain=tag, total=True)
    seconds, g = time.time() - begin, f.track(evaporation=box)
    e = o.evaporation.sum("time")
    moves = f.tables(200)[0].moved
    much = lambda name: sum(m.kg.sum() for m in moves if m.process == name)
    print("reach", reach, f"{seconds:.0f} s, most splits per hour {max(f.splits.values())}",
          {n: round(100 * float(kg(o[n]) / kg(o.tagged)), 1) for n in ("evaporation", "edge", "unexplained", "air")},
          f"misplaced next to base {float(abs(e / e.sum() - ref / ref.sum()).sum() / 2):.1%}",
          f"backward/forward - 1: {float(kg(o.evaporation * box) / kg(g.rain * tag)) - 1:.1e}",
          f"repair/wind {much('repair') / much('wind'):.1%}", flush=True)
    model.Grid.matrix = normal
