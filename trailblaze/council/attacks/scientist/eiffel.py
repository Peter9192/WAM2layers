import time, glob, warnings
from defs import *
import xarray as xr
import weather as W
warnings.filterwarnings("ignore")
R=str(Path.home()/"wam2layers/council/_shared/reference-eiffel")
ds=xr.concat([xr.open_dataset(f).load() for f in sorted(glob.glob(R+"/preprocessed_data/*.nc"))],"time").sel(time=slice("2021-07-01","2021-07-15T00"))
reg=xr.open_dataarray(R+"/region-eiffel.nc"); reg=reg.isel(time=0,drop=True) if "time" in reg.dims else reg
reg=np.nan_to_num(reg.reindex(latitude=ds.latitude,longitude=ds.longitude,method="nearest",tolerance=.01).values)
print(ds.sizes, reg.sum(), flush=True)
pair=lambda n:np.stack([ds[n+"_lower"].values,ds[n+"_upper"].values],1)
full=dict(water=pair("s"),fx=pair("fx"),fy=pair("fy"),rain=ds.precip.values,evaporation=ds.evap.values)
n=len(ds.time)-1; b={h:Back(h) for h in ("apart","net","spread")}; t=time.time(); H=[]
for i in range(n)[::-1]:
    w={k:v[i:i+2].astype(float) for k,v in full.items()}|{"grid":ds[["latitude","longitude"]]}
    mv,area,held=W.all_moves(w,lambda net:3*abs(net),300); H.append(held)
    for m in mv[::-1]:
        for x in b.values(): x.step(m, reg*(i>=n-48))
    if i%84==0: print(i,round(time.time()-t),{k:x.show()[0] for k,x in b.items()},flush=True)
print("held back mean/max",np.mean(H),max(H))
for k,x in b.items(): print(k,*x.show(),"misplaced vs spread",round(misplaced(x.o["found"],b["spread"].o["found"]),4), "largest tag/water",round(float((x.t/mv[0].before).max()),4))
np.savez("eiffel.npz",**{k:x.o["found"] for k,x in b.items()})
