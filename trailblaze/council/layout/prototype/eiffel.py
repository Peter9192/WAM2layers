"""Eiffel on the stored forcing: budget, time, and against the output of main. python eiffel.py [longest] [halfway]"""
import sys, time, numpy as np, xarray as xr
from pathlib import Path
from flow import *
R=Path.home()/"wam2layers/council/_shared/reference-eiffel"
f=old_forcing(sorted((R/"preprocessed_data").glob("*.nc")))
reg=np.nan_to_num(xr.open_dataarray(next(R.glob("region*.nc"))).values)[...,None].astype(float)
longest=float(sys.argv[1]);
if "halfway" in sys.argv:
    r=f.rain.values.copy(); f["rain"]=(f.rain.dims,np.concatenate([r[:1],(r[1:]+r[:-1])/2])); e=f.evaporation.values.copy(); f["evaporation"]=(f.rain.dims,np.concatenate([e[:1],(e[1:]+e[:-1])/2]))
import yaml; print({k:v for k,v in yaml.safe_load(open(next(R.glob("*.yaml")))).items() if "date" in k or "time" in k or "kvf" in k})
t=f.time.values; print(t[0],t[-1],f.sizes)
late=((t>np.datetime64("2021-07-13T00"))&(t<=np.datetime64("2021-07-15T00")))[:,None,None,None]*reg

if "spread" in sys.argv:  # the rule of main: water that appears is like the rest of the cell; what vanishes has no tag
    import moves
    from moves import carry
    def spread(m,c,tag,books):
        c=part(c*m.after[...,None],m.after-m.appeared); cells,g,e=carry(m.reverse,c,tag); books["found"]+=g; books["edge"]+=e; books["tagged"]+=m.rain.sum(0)[...,None]*tag; return part(cells,m.before)
    from moves import part
    moves.backward=spread
fl=Flow(f,longest_step=longest);  t0=time.perf_counter(); o=fl.track(rain=late); print(longest,sys.argv[2:],"time",round(time.perf_counter()-t0),"steps",fl.steps_done,"held",fl.held)
print({k:f"{v:.2%}" for k,v in budget(o).items()}, "tagged", o["tagged"].sum())
q=[xr.open_dataset(p) for p in sorted((R/"output").glob("*.nc"))]; print(list(q[0].data_vars), len(q))
e=sum(np.nan_to_num(d["e_track"].values.squeeze()) for d in q); e=e.reshape(-1,*e.shape[-2:]).sum(0); a=o["found"][...,0]/fl.area
for name,w in (("all cells",slice(None)),("without the outer ring",slice(1,-1))):
    x,y=(a*fl.area)[w,w],(e*fl.area)[w,w]; print(name,"misplaced vs main",abs(x/x.sum()-y/y.sum()).sum()/2,"total ratio",x.sum()/y.sum())
tp=sum(np.nan_to_num(d["tagged_precip"].values.squeeze()) for d in q); tp=tp.reshape(-1,*tp.shape[-2:]).sum(0); print("tagged ratio to main",(o["tagged"][...,0]).sum()/(tp*fl.area).sum())
np.save(f"/tmp/claude-1000/s/803622187199/scratchpad/eiffel_{'_'.join(sys.argv[1:])}.npy",a)
