import numpy as np, wam2layers as wam
r,w,u=4/86400,25.,10.; d=wam.made_up(hours=480,longitude=np.arange(30)*.9,water=w,east=u,rain=r,evaporation=r,every=6); x=(np.arange(30)+.5)*.9*111194.93
i=wam.track(d,evaporation=1,longest_step=3600).in_air.sum("layer").values.squeeze()/w; print("theory off",abs(i-(1-np.exp(-r*x/w/u))).max())
