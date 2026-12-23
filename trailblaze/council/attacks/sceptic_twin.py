"""Run as: python sceptic_twin.py A (or B, C), with the environment of base.

Weather whose books close; then errors are added to the data. Which treatment finds the true origins back?"""
import sys
U=[0]
from pathlib import Path
import numpy as np, xarray as xr
D=Path.home()/"wam2layers/council/designs"
H=72; NY,NX=15,81; LOW,HIGH,R=15.,10.,10/86400
def data(case,seed=0,amp=0.28):
    one=np.ones((H+1,NY,NX)); t=np.datetime64("2000-01-01","ns")+np.arange(H+1)*np.timedelta64(1,"h")
    f=dict(s_lower=LOW*one,s_upper=HIGH*one,fx_lower=LOW*3*one,fx_upper=HIGH*8*one,fy_lower=0*one,fy_upper=0*one,precip=R*one,evap=R*one)
    rng=np.random.default_rng(seed)
    if case=="noise": # whole column wrong, by 0.28 mm per hour and cell
        e=rng.normal(0,amp,one.shape); f["s_lower"]=f["s_lower"]+e*.6; f["s_upper"]=f["s_upper"]+e*.4
    if case=="half evaporation": f["evap"]=f["evap"]/2
    if case=="dipole": f["evap"][:,:,20:35]*=.5; f["evap"][:,:,35:50]*=1.5  # too little upwind, too much further on
    if case=="patch": f["evap"][:,:,40:48]*=0.  # evaporation missing over 220 km
    if case=="jump": # every 12 h a smooth, wide correction that stays in the data for 12 h
        x=np.arange(NX)
        for k in range(1,H//12): f["s_lower"][12*k:12*k+12]+=1.5*np.sin(2*np.pi*(x/40+rng.random()))
    return xr.Dataset({k:(("time","latitude","longitude"),v) for k,v in f.items()},dict(time=t,latitude=(NY//2-np.arange(NY))*.25,longitude=np.arange(NX)*.25))
tag=np.zeros((NY,NX)); tag[4:11,55:62]=1; late=H-12
def A(ds,reach):
    from model import Flow
    b=lambda n:xr.concat([ds[f"{n}_lower"],ds[f"{n}_upper"]],"layer")
    w=xr.Dataset(dict(water=b("s"),east=b("fx"),north=b("fy"),rain=ds.precip,evaporation=ds.evap))
    where=xr.DataArray(tag,dims=("latitude","longitude"))*(xr.DataArray(np.arange(H+1)>=late,dims="time"))
    r=Flow(w,reach=reach).track(rain=where.assign_coords(time=ds.time,latitude=ds.latitude,longitude=ds.longitude),total=True)
    kg=lambda n:(r[n]*r.area)
    U[0]=float(abs(kg("unexplained")).sum()/kg("tagged").sum())
    return kg("evaporation").values.squeeze(),*(float(kg(n).sum()/kg("tagged").sum()) for n in("evaporation","edge","unexplained","air"))
def B(ds,_):
    from follow import Weather,ledgers; from adjoint import backward
    r=backward(ledgers(Weather(ds),0,H,600,3,True),lambda i:tag.reshape(-1,1) if i is None or i>=late else None,(NY,NX))
    t=r["tagged"].sum(); U[0]=float(abs(r["unexplained"]).sum()/t); return r["evaporation"].reshape(NY,NX),*(r[n].sum()/t for n in("evaporation","edge","unexplained","air"))
def C(ds,mode):
    from weather import all_moves; from moves import follow
    p=lambda n:np.stack([ds[n+"_lower"].values,ds[n+"_upper"].values],1)
    w=dict(water=p("s"),fx=p("fx"),fy=p("fy"),rain=ds.precip.values,evaporation=ds.evap.values,grid=ds[["latitude","longitude"]])
    m,_,_=all_moves(w,lambda n:3*abs(n),600); r=follow(m,lambda i:tag*(i>=late*6),backward=True,unexplained=mode)
    t=r["tagged"].sum(); U[0]=float(abs(r["unexplained"]).sum()/t); return r["to ground"],*(r[n].sum()/t for n in("to ground","edge","unexplained","in air"))
if __name__=="__main__":
    which=sys.argv[1]; sys.path.insert(0,str(D/which/"prototype"))
    modes={"A":[(A,0),(A,3e5)],"B":[(B,"net")],"C":[(C,"apart"),(C,"like its surroundings")]}[which]
    for f,o in modes:
        truth=f(data("clean"),o); m0=truth[0]
        print(f"{which} {str(o):22} clean             ",*(f"{v:7.1%}" for v in truth[1:]))
        for case in ("noise","jump","half evaporation","dipole","patch"):
            r=f(data(case),o); m=r[0]
            print(f"{which} {str(o):22} {case:17}",*(f"{v:7.1%}" for v in r[1:]),f"pattern misplaced {abs(m/m.sum()-m0/m0.sum()).sum()/2:.1%}",f"map of unexplained, sum of |.|: {U[0]:.1%}",flush=True)
