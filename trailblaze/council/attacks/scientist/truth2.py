"""A made-up world where the truth is known: steady wind, rain = evaporation. Then errors like ERA5's in the water."""
import warnings, sys
from defs import *
import weather as W, xarray as xr
from scipy.ndimage import gaussian_filter
sys.path.insert(0,str(Path.home()/"wam2layers/council/designs/A/prototype"))
import importlib.util
sp=importlib.util.spec_from_file_location("amodel",str(Path.home()/"wam2layers/council/designs/A/prototype/model.py")); A=importlib.util.module_from_spec(sp); sp.loader.exec_module(A)
rng=np.random.default_rng(3); T,M,N=24*10+1,30,60
lat=np.arange(M)[::-1]*.25-3.625; lon=np.arange(N)*.25
grid=xr.Dataset(coords=dict(latitude=lat,longitude=lon))
one=np.ones((T,1,M,N)); E=5/86400; tag=np.zeros((M,N)); tag[12:18,44:50]=1
true=dict(water=25*one,fx=25*4*one,fy=0*one,rain=E*one[:,0],evaporation=E*one[:,0],grid=grid)
def noise(sig,shape=(T,M,N)):
    e=rng.normal(size=shape)
    if sig: e=gaussian_filter(e,(0,sig,sig),mode="wrap")
    return e/e.std()
def back(w):
    b={h:Back(h) for h in ("apart","net","spread")}
    for i in range(T-1)[::-1]:
        ww={k:(v if k=="grid" else v[i:i+2]) for k,v in w.items()}
        mv,area,_=W.all_moves(ww,lambda n:0*n,600)
        for m in mv[::-1]:
            for x in b.values(): x.step(m,tag*(i>=T-25))
    res={k:(x.o["found"],x.show()[0]) for k,x in b.items()}
    d=("time","layer","latitude","longitude"); s=("time","latitude","longitude")
    ds=xr.Dataset({"water":(d,w["water"]),"east":(d,w["fx"]),"north":(d,w["fy"]),"rain":(s,w["rain"]),"evaporation":(s,w["evaporation"])},
        coords=dict(time=np.datetime64("2021-07-01","ns")+np.arange(T)*np.timedelta64(1,"h"),latitude=lat,longitude=lon))
    where=xr.DataArray(tag,dims=s[1:],coords=grid.coords)*(ds.time>=ds.time[T-25])
    for reach in (300e3,1000e3):
        r=A.track(ds,rain=where,total=True,mixing=0,reach=reach,longest_step=600)
        a=r.area.values[:,None]; tot=float((r.tagged*r.area).sum())
        res[f"A {reach/1e3:.0f} km"]=(r.evaporation.values[0]*a,{k:f"{100*float((r[k]*r.area).sum())/tot:.1f}%" for k in ("evaporation","edge","unexplained","air")})
    return res
def report(name,w,truth,ts):
    print("==",name)
    res=back(w)
    for k,(f,b) in res.items(): print(f"  {k:10} found/true {f.sum()/truth.sum():.3f}  misplaced {100*misplaced(f,truth):.1f}%  {b}",flush=True)
ref=back(true); truth=ref["apart"][0]; print("truth",{k:v[1] for k,v in ref.items()},flush=True)
cases={}
def windy(sig):
    a,b=noise(sig)[:,None],noise(sig)[:,None]
    d=lambda x,ax:(np.roll(x,-1,ax)-np.roll(x,1,ax))/2
    div=np.abs(d(a,3)+d(b,2)).mean()/27800*3600   # mm/h per unit of flux
    k=.32/div
    return true|{"fx":true["fx"]+k*a,"fy":k*b}, k
for sig,n in ((2,"100"),(8,"500")):
    w,k=windy(sig); cases[f"wind: hourly errors in patches of {n} km, 0.32 mm/h, {k:.0f} kg/m/s next to 100"]=w
cases["evaporation in the data 20% too high"]=true|{"evaporation":1.2*true["evaporation"]}
for k,w in cases.items(): report(k,w,truth,None)
