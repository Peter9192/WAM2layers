import sys; which=sys.argv[1]; sys.argv=["x",which]
src=open("noise.py").read().split("clean=None")[0]; exec(src.replace("nt=97","nt=241").replace("w.time[72]","w.time[216]").replace("i>=72*6","i>=216*6").replace("i>=72","i>=216"))
import numpy as np
def show(name,ds):
    o=globals()[which](ds);T=o["tagged"].sum();print(which,name,{k:round(100*float(o[k].sum()/T),1) for k in("evaporation","edge","air","unexplained")},flush=True)
d=world(0)
for bias in (1,2,4):  # rain reported this many times too low
    show(f"10 days, still air, constant water, evaporation {bias} x rain",d.assign(precip=d.precip/bias,fx_lower=0*d.fx_lower,fx_upper=0*d.fx_upper))
