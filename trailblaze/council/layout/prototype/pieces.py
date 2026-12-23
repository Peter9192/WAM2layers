"""Pieces of the scripts that need a wing: do the hooks of the core carry them?  run: ./run.sh ../prototype/pieces"""
import numpy as np, xarray as xr, wam2layers as wam, moves as mv
from dataclasses import replace
D="tests/test_data/"
q=111194.93/3600/4; toy=wam.made_up(hours=2,longitude=np.arange(9.),water=8,east=q)
p=wam.track(toy,air=toy.water.isel(time=0)*(toy.longitude==2),longest_step=3600); print("paper",p.in_air.values.squeeze()[2:6])
f=wam.open_forcing(D+"verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"); rain=wam.region(D+"region_rhine.nc",f)*wam.during(f,"2022-08-31T12")
fl=wam.Flow(f,keep=True); o=fl.track(rain=rain); t=o.tagged.sum()
# film: before + named changes = after, backward
tag=(rain*xr.ones_like(f.rain)).transpose("time","latitude","longitude").values[...,None]; c=np.zeros((2,41,41,1)); worst=0; hide={}
B=lambda:{k:np.zeros((41,41,1)) for k in ("found","edge","appeared","vanished","tagged")}
for i in reversed(range(23)):
    for m in reversed(fl.moves(i)):
        e=mv.backward(m,c,tag[i+1],B()); ch=mv.changes(m.reverse,c)
        ch["evaporation"]=ch.pop("rain"); ch["rain"]=m.rain[...,None]*tag[i+1]; ch["unexplained"]=m.vanished[...,None]*e-m.appeared[...,None]*c
        g=m.before[...,None]*e-m.after[...,None]*c-sum(ch.values()); worst=max(worst,abs(g).max())
        for k,v in ch.items(): hide[k]=max(hide.get(k,0),abs(g+v).max())
        c=e
top=(m.after.max()); print("film: gap",worst/top,"hidden one:",{k:f"{v/top:.0e}" for k,v in hide.items()}, set(hide)==set(wam.PROCESSES))
# doubt: another accounting rule is a change of the moves: vanished water takes its tag to an address of its own
class Apart(wam.Flow):
    def moves(self,i): return [replace(m,edge_out=m.edge_out+m.vanished,vanished=0*m.vanished) for m in super().moves(i)]
a=Apart(f).track(rain=rain); print("apart",{k:f"{float(v/t):.1%}" for k,v in a.sum(["latitude","longitude"]).drop_vars("in_air").items()}, "in air",float(a.in_air.sum()/t))
# steps for the gamer
import time; s=np.zeros((2,41,41,3)); z=np.zeros((41,41,3)); b={k:np.zeros((41,41,3)) for k in B()}; m=fl.moves(3)[0]; t0=time.perf_counter()
for _ in range(500): s=mv.forward(m,s,z,b)
print("steps per second, three colours",500/(time.perf_counter()-t0))
b1=wam.track(f,rain={"all":rain,"half":rain*.5}).found; print("dict of tags",b1.dims,float(b1.sel(tag="half").sum()/b1.sel(tag="all").sum()))
