"""How often does the range contain the truth? Storms with random winds, water and mixing."""
import sys, numpy as np, wam2layers as wam
from wam2layers.wings import doubt
rng=np.random.default_rng(int(sys.argv[1])); n=int(sys.argv[2]); rows=[]
fix=lambda v,b:doubt.Assume(v,b,"test")
A=doubt.Assumptions(mixing=fix(3,(0,10)),layers=fix(2,(2,2)),longest_step=fix(600,(600,600)),unexplained=fix("net",("net","net")),cells=fix(1,(1,2)))
for k in range(n):
    a,b=rng.uniform(-6,6,2),rng.uniform(-6,6,2); low=(rng.uniform(3,9),a[0]); high=(rng.uniform(6,18),b[0])
    m=rng.uniform(0,10); W=(rng.uniform(8,25),rng.uniform(5,15)); P=rng.uniform(5,40)/86400
    x=rng.uniform(4,10); y=rng.uniform(-3,1); w=rng.uniform(1.5,5)
    s=doubt.storm(m,low,high,W,P,box=(x,y,x+w,y+w))
    if s.truth<.005: continue
    ans=doubt.ask(s.forcing,rain=s.rain,assume=A)
    q=lambda r:float((r.found*r.area*s.box).sum()/wam.budget(r).tagged)
    v=[q(r) for r in ans.runs]; out=[]
    i,j=int(np.argmin(v)),int(np.argmax(v))
    d=lambda i:q(ans._added(i,"cells")[0][0])-v[i]
    dl,dh,dc=d(i),d(j),d(0)
    for M in (0,1,2,3,4):
        lo=min(v[i],v[i]+M*dl,v[0]+M*dc,v[j]+M*dh); hi=max(v[j],v[j]+M*dh,v[0]+M*dc,v[i]+M*dl)
        out.append((lo<=s.truth<=hi,hi-lo))
    rows.append(out)
R=np.array(rows,float)
for k,M in enumerate((0,1,2,3,4)): print(f"margin {M}: contains the truth in {R[:,k,0].mean():.0%} of {len(R)} storms; mean width {R[:,k,1].mean():.4f}")
