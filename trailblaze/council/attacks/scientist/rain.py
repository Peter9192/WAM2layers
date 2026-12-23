import sys; from pathlib import Path
H=Path.home()/"wam2layers/council"; sys.path.insert(0,str(H/"designs/A/prototype"))
import numpy as np, xarray as xr
from wam2layers import *
D=str(H/"base/tests/test_data/")+"/"
w=read(D+"verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc")
tag=region(D+"region_rhine.nc",w)*(w.time.dt.hour>=12)
r=track(w,rain=tag,total=True)
fell=(w.rain.isel(time=slice(13,24)).sum("time")*3600*tag.isel(time=-1)); true=float((fell*r.area).sum())
print("A tagged / rain that fell 12-23 h:", float(kg(r.tagged))/true)
