"""Check pairs.py against last round: evaporation in box A that rains in box B, both ways."""
import sys, numpy as np, pairs, numba
numba.set_num_threads(4)
limit=float(sys.argv[1]); want=float(sys.argv[2])
lat,lon,d=pairs.load('../_shared/reference-eiffel/preprocessed_data',1,14)
a,dx,dy=pairs.grid(lat,lon); ny,nx=lat.size,lon.size; n=2520; P=6
A=np.zeros((ny,nx),bool); B=A.copy(); A[30:60,64:128]=1; B[40:90,128:240]=1
res={}
for back in (False,True):
    old,new=(np.zeros((1,ny,2,nx,1),'f4') for _ in range(2)); part=np.zeros((1,ny,nx,1),'f4')
    owner=np.where(B if back else A,0,-1); ks=range(n-1,-1,-1) if back else range(n)
    for i in range(0,n,P):
        W=[np.stack(x) for x in zip(*(pairs.weights(d,a,dx,dy,k,7.5,480,limit,back) for k in ks[i:i+P]))]
        pairs.steps(old,new,part,*W,owner)
    res[back]=part[0,...,0][A if back else B].astype('f8').sum()
print(f"limit {limit}: backward/forward {100*(res[True]/res[False]-1):+.2f}%, last round {want:+.1f}%")
