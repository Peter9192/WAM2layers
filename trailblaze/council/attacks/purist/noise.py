import sys, numpy as np, xarray as xr
which=sys.argv[1]; D="/home/peter/wam2layers/council/designs/"
sys.path.insert(0,D+which+"/prototype")
if which=="A": sys.path.insert(0,D+"A/prototype")
lat=np.arange(55,44.9,-.25);lon=np.arange(0,10.1,.25);nt=97
def world(sd,seed=1):
    r=np.random.default_rng(seed);t=np.datetime64("2022-08-01","ns")+np.arange(nt)*np.timedelta64(1,"h")
    o=np.ones((nt,41,41));noise=1+sd*r.normal(size=o.shape)
    f=lambda x:(("time","latitude","longitude"),x)
    return xr.Dataset(dict(s_lower=f(12*noise),s_upper=f(8*noise),fx_lower=f(12*2*o),fx_upper=f(8*2*o),fy_lower=f(0*o),fy_upper=f(0*o),precip=f(8/86400*o),evap=f(8/86400*o)),dict(time=t,latitude=lat,longitude=lon))
rg=np.zeros((41,41));rg[14:26,26:36]=1
def A(ds):
    ds.to_netcdf("w.nc");from data import two_layers;from model import Flow
    w=two_layers("w.nc").load();o=Flow(w).track(rain=xr.DataArray(rg,dims=("latitude","longitude"),coords=dict(latitude=lat,longitude=lon))*(w.time>=w.time[72]),total=True)
    k=lambda n:(o[n]*o.area).sum(["time","layer"] if n=="air" and 0 else [d for d in o[n].dims if d not in("latitude","longitude")]).transpose("latitude","longitude").values
    return {"evaporation":k("evaporation"),"edge":k("edge"),"air":k("air"),"unexplained":k("unexplained"),"tagged":k("tagged")}
def B(ds):
    from adjoint import backward;from follow import Weather,ledgers
    return backward(ledgers(Weather(ds),0,nt-1,600,3,True),lambda i:rg.reshape(-1,1) if i is None or i>=72 else None,(41,41))
def C(ds,un="apart"):
    from moves import follow;from weather import all_moves
    p=lambda n:np.stack([ds[n+"_lower"].values,ds[n+"_upper"].values],1)
    m,_,h=all_moves(dict(water=p("s"),fx=p("fx"),fy=p("fy"),rain=ds.precip.values,evaporation=ds.evap.values,grid=ds[["latitude","longitude"]]),lambda n:3*abs(n))
    o=follow(m,lambda i:rg*(i>=72*6),backward=True,unexplained=un);o["evaporation"]=o.pop("to ground");o["air"]=o.pop("in air");return o
clean=None
for sd in(0,.005,.01,.02):
  for un in (("apart","like its surroundings") if which=="C" else ("",)):
    o=(C(world(sd),un) if which=="C" else globals()[which](world(sd)))
    T=o["tagged"].sum();e=o["evaporation"].reshape(41,41)
    if sd==0: clean=e
    print(which,un,"noise",sd,{k:round(100*float(o[k].sum()/T),1) for k in("evaporation","edge","air","unexplained")},"map vs clean %.1f%%"%(50*abs(e/e.sum()-clean/clean.sum()).sum()),flush=True)
