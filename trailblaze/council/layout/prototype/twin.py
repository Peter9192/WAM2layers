"""The attackers' weather with a known truth and errors in the data, for this core with "net"."""
import sys, numpy as np, xarray as xr
sys.path.insert(0,"/home/peter/wam2layers/council/attacks")
import sceptic_twin as T
from flow import *
late=(np.arange(T.H+1)>=T.late+1)[:,None,None,None]*T.tag[...,None]
truth=None
for case in ("clean","noise","jump","half evaporation","dipole","patch"):
    fl=Flow(old_forcing(T.data(case))); o=fl.track(rain=late); b=budget(o); m=o["found"][...,0]
    if truth is None: truth=m
    print(f"{case:17}",*(f"{k} {b[k]:7.1%}" for k in("found","edge","appeared","vanished","unexplained","in_air")),f"misplaced {abs(m/m.sum()-truth/truth.sum()).sum()/2:.1%}",flush=True)
# the purist's: rain reported too low, still air, ten days
for few in (1,2,4):
    H=240; one=np.ones((H+1,41,41)); lat=np.arange(55,44.9,-.25); lon=np.arange(0,10.1,.25)
    v=dict(s_lower=12*one,s_upper=8*one,fx_lower=0*one,fx_upper=0*one,fy_lower=0*one,fy_upper=0*one,precip=8/86400/few*one,evap=8/86400*one)
    ds=xr.Dataset({k:(("time","latitude","longitude"),x) for k,x in v.items()},dict(time=np.datetime64("2000-01-01","ns")+np.arange(H+1)*np.timedelta64(1,"h"),latitude=lat,longitude=lon))
    tag=np.zeros((H+1,41,41,1)); tag[217:,14:26,26:36]=1
    b=budget(Flow(old_forcing(ds),longest_step=1800).track(rain=tag)); print("rain / ",few,{k:f"{x:.1%}" for k,x in b.items()})
