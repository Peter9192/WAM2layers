"""The Eiffel maps of eiffel.py against `base` (run by team A) and `main`. python against_base.py map.npy ..."""
import sys, numpy as np, xarray as xr
from pathlib import Path
S=Path("/tmp/claude-1000/s/803622187199/scratchpad"); R=Path.home()/"wam2layers/council/_shared/reference-eiffel/output"
def total(folder):
    q=[xr.open_dataset(p) for p in sorted(folder.glob("backtrack_*.nc"))]; print(folder,len(q),dict(list(q[0].attrs.items())[:3]))
    return sum(np.nan_to_num(d["e_track"].values.squeeze()).reshape(-1,121,321).sum(0) for d in q), sum(np.nan_to_num(d["tagged_precip"].values.squeeze()).reshape(-1,121,321).sum(0) for d in q), q[0].latitude.values
k=np.load(Path(__file__).with_name("base_eiffel.npz")); b,bt,lat=(k[n].astype(float) for n in ("e_track","tagged_precip","latitude")); m,mt,_=total(R); area=(np.sin(np.deg2rad(lat+.125))-np.sin(np.deg2rad(lat-.125)))[:,None]
maps={"base":b,"main":m}|{p:np.load(S/p) for p in sys.argv[1:]}
miss=lambda x,y:abs(x*area/(x*area).sum()-y*area/(y*area).sum()).sum()/2
for n,x in maps.items(): print(f"{n:32} next to base: misplaced {miss(x,b):.2%} total {(x*area).sum()/(b*area).sum():.4f}; next to main: {miss(x,m):.2%} {(x*area).sum()/(m*area).sum():.4f}")
print("base found", (b*area).sum()/(bt*area).sum(), "main", (m*area).sum()/(mt*area).sum())
