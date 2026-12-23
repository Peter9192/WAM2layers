"""Eiffel at 0.25 and at 0.5 degrees: how long until the first answer, and what does it cost?
Usage: heavy.sh python evidence_play.py"""
import glob, time, warnings
from wings import *

warnings.filterwarnings("ignore")
E = str(BASE.parent / "_shared/reference-eiffel")
fine = two_layers(sorted(glob.glob(E + "/preprocessed_data/*.nc"))).sel(time=slice("2021-07-01", "2021-07-15T00")).load()
fine = fine.isel(latitude=slice(0, 120), longitude=slice(0, 320))
r = xr.open_dataarray(E + "/region-eiffel.nc").drop_vars("time", errors="ignore")
r = r.reindex(latitude=fine.latitude, longitude=fine.longitude, method="nearest", tolerance=.01).fillna(0)
maps = {}
for n in (4, 2, 1):
    begin = time.time()
    w = fine if n == 1 else fewer_cells(fine, n)
    tag = r.coarsen(latitude=n, longitude=n).mean()
    f = Flow(w, longest_step=3600)
    begin2 = time.time(); f.tables(len(f.seconds) - 1); first = time.time() - begin2
    o = f.track(rain=tag * (w.time >= np.datetime64("2021-07-13")), total=True)
    e = maps[n] = o.evaporation.isel(time=0)
    print(f"{0.25 * n} degrees: {time.time() - begin:.1f} s, first hour after {first:.2f} s, {sum(f.splits.values())} steps",
          {k: round(100 * float(kg(o[k]) / kg(o.tagged)), 1) for k in ("evaporation", "edge", "unexplained", "air")}, flush=True)
for n in (2, 4):
    e = maps[1].coarsen(latitude=n, longitude=n).mean()
    a, b = (x.values * x.area.values[:, None] for x in (e, maps[n]))
    print(0.25 * n, f"degrees misplaces {abs(a / a.sum() - b / b.sum()).sum() / 2:.1%} next to 0.25")
