"""Unexplained water per column, added up over 12 hours, as part of all water; for right and wrong winds."""
import numpy as np, wam2layers as wam, glob
D="tests/test_data/verify_output/preprocessed_data/"
def doubt(f,hours=12):
    fl=wam.Flow(f); n=len(fl.seconds); r=np.array([sum((m.appeared-m.vanished).sum(0) for m in fl.moves(i)) for i in range(n)])
    n=n//hours*hours or n; return max(abs(r[k:k+hours].sum(0)).sum()/(f.water.values[k].sum(0)*fl.area).sum() for k in range(0,n,hours))
for p in sorted(glob.glob(D+"*.nc")):
    f=wam.open_forcing(p); print(p[-29:-21],{n:f"{doubt(g):.1%}" for n,g in {"right":f,"south wind reversed":f.assign(north=-f.north),"east wind reversed":f.assign(east=-f.east),"east wind halved":f.assign(east=f.east/2),"rain x 24":f.assign(rain=f.rain*24) if p[-29:-25]!="1979" else f}.items()})
