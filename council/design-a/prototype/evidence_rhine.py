"""The numbers in the design for the small Rhine case."""
import numpy as np
import xarray as xr
from wings import *

w = two_layers()
rhine, late = region(DATA / "region_rhine.nc", w), w.time.dt.hour >= 12
box = region([0, 48, 6, 52], w)
ref = xr.open_dataset(DATA / "verify_output/backtrack_2022-08-31T18-00.nc").e_track.squeeze(drop=True)
for reach in (0, 1e5, 3e5, 1e6, 1e8):
    f = Flow(w, reach=reach)
    o, g = f.track(rain=rhine * late), f.track(evaporation=box)
    part = {n: round(100 * float(kg(o[n]) / kg(o.tagged)), 2) for n in ("evaporation", "edge", "unexplained", "air")}
    e = o.evaporation.sel(time=o.time.dt.hour >= 18).sum("time")
    print(f"reach {reach/1e3:.0f} km", part, "sum - 100%:", f"{float(sum(kg(o[n]) for n in part)/kg(o.tagged)) - 1:.0e}",
          f"backward/forward - 1: {float(kg(o.evaporation * box) / kg(g.rain * rhine * late)) - 1:.0e}",
          f"18-23 h next to base: total {float(e.sum()/ref.sum()) - 1:+.1%}, pattern {float(abs(e - ref).sum()/ref.sum()):.1%}")
