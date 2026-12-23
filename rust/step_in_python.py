"""One backward step in plain numpy and with numba, on made-up data of the Eiffel size. Only for timing."""
import time, numpy as np, numba as nb
ny,nx=121,321; r=np.random.default_rng(0); f=lambda a,b: r.uniform(a,b,(ny,nx)).astype("f4")
s0=np.stack([f(5,15),f(8,20)]); s1=s0*f(.99,1.01); fx=np.stack([f(-200,300)]*2); fy=np.stack([f(-200,200)]*2); E=f(0,5e-5); P=f(0,5e-5)
lat=60-np.arange(ny)*.25; area=(111e3*.25)**2*np.cos(np.deg2rad(lat)).astype("f4")[:,None]; dy=np.float32(27700); dx=(area/dy); dt=np.float32(480); kvf=np.float32(3); mask=(f(0,1)>.5).astype("f4")
def step_numpy(st,acc):
    FX,FY,R=[],[],[]
    for k in (0,1):
        a,b=fx[k]*dy,fy[k]*dx; tot=np.abs(a)+np.abs(b); most=.5*s1[k]*area/dt
        fac=np.where(tot>most,most/tot,np.float32(1)); FX.append(a*fac); FY.append(b*fac); R.append(np.minimum(st[k]/s1[k],1))
    div=[(np.gradient(FX[k],axis=1)-np.gradient(FY[k],axis=0))/area for k in (0,1)]
    m=(s0+s1)/2; rel=m[0]/(m[0]+m[1]); fu=s1[0]-s0[0]+dt*(div[0]+P*rel); fl=s1[1]-s0[1]+dt*(div[1]+P*(1-rel)-E)
    fz=fl-s1[1]/(s1[0]+s1[1])*(fu+fl); lim=np.minimum(m[0],m[1])/(kvf+1); d=-np.clip(fz,-lim,lim)/dt
    ex=np.where(d>=0,d*R[0],d*R[1])+kvf*np.abs(d)*(R[0]-R[1]); rain=P*s1[0]/(s1[0]+s1[1]); src=[rain,P-rain]; out=E*R[1]
    for k in (0,1):
        u=np.zeros((ny,nx+1),"f4"); v=np.zeros((ny+1,nx),"f4")
        U=-.5*(FX[k][:,1:]+FX[k][:,:-1]); u[:,1:-1]=np.where(U>0,U*R[k][:,:-1],U*R[k][:,1:])
        V=-.5*(FY[k][1:]+FY[k][:-1]); v[1:-1]=np.where(V>0,V*R[k][1:],V*R[k][:-1])
        inflow=(u[:,:-1]-u[:,1:]+v[1:]-v[:-1])/area
        st[k]+=dt*(inflow+(ex if k else -ex)+mask*src[k]-(out if k else 0))
    st[:,0]=st[:,-1]=0; st[:,:,0]=st[:,:,-1]=0
    eu=np.maximum(st[0]-s0[0],0); el=np.maximum(st[1]-s0[1],0); st[0]+=el-eu; st[1]+=eu-el
    acc[0]+=dt*out; acc[1]+=np.maximum(-st[0],0)+np.maximum(-st[1],0); np.maximum(st,0,out=st); np.minimum(st,s0,out=st)
@nb.njit(fastmath=False)
def step_nb(st,acc,FX,FY,R,s0,s1,fx,fy,E,P,area,dx,dy,dt,kvf,mask):
    h=nb.float32(.5)
    for k in range(2):
        for j in range(ny):
            for i in range(nx):
                a=fx[k,j,i]*dy; b=fy[k,j,i]*dx[j]; tot=abs(a)+abs(b); most=h*s1[k,j,i]*area[j]/dt
                fac=most/tot if tot>most else nb.float32(1); FX[k,j,i]=a*fac; FY[k,j,i]=b*fac; R[k,j,i]=min(st[k,j,i]/s1[k,j,i],nb.float32(1))
    for j in range(1,ny-1):
        for i in range(1,nx-1):
            m0=h*(s0[0,j,i]+s1[0,j,i]); m1=h*(s0[1,j,i]+s1[1,j,i]); ru=P[j,i]*m0/(m0+m1)
            D0=h*(FX[0,j,i+1]-FX[0,j,i-1]+FY[0,j-1,i]-FY[0,j+1,i])/area[j]; D1=h*(FX[1,j,i+1]-FX[1,j,i-1]+FY[1,j-1,i]-FY[1,j+1,i])/area[j]
            fu=s1[0,j,i]-s0[0,j,i]+dt*(D0+ru); fl=s1[1,j,i]-s0[1,j,i]+dt*(D1+P[j,i]-ru-E[j,i])
            fz=fl-s1[1,j,i]/(s1[0,j,i]+s1[1,j,i])*(fu+fl); lim=min(m0,m1)/(kvf+nb.float32(1)); d=-max(min(fz,lim),-lim)/dt
            ex=(d*R[0,j,i] if d>=0 else d*R[1,j,i])+kvf*abs(d)*(R[0,j,i]-R[1,j,i]); rain=P[j,i]*s1[0,j,i]/(s1[0,j,i]+s1[1,j,i]); out=E[j,i]*R[1,j,i]
            n0=nb.float32(0); n1=nb.float32(0)
            for k in range(2):
                w=-h*(FX[k,j,i-1]+FX[k,j,i]); w=w*(R[k,j,i-1] if w>0 else R[k,j,i]); e=-h*(FX[k,j,i+1]+FX[k,j,i]); e=e*(R[k,j,i] if e>0 else R[k,j,i+1])
                s=-h*(FY[k,j+1,i]+FY[k,j,i]); s=s*(R[k,j+1,i] if s>0 else R[k,j,i]); n=-h*(FY[k,j-1,i]+FY[k,j,i]); n=n*(R[k,j,i] if n>0 else R[k,j-1,i])
                q=(w-e+s-n)/area[j]
                if k==0: n0=st[0,j,i]+dt*(q-ex+mask[j,i]*rain)
                else: n1=st[1,j,i]+dt*(q+ex+mask[j,i]*(P[j,i]-rain)-out)
            eu=max(n0-s0[0,j,i],nb.float32(0)); el=max(n1-s0[1,j,i],nb.float32(0)); n0+=el-eu; n1+=eu-el
            acc[0,j,i]+=dt*out; acc[1,j,i]+=max(-n0,nb.float32(0))+max(-n1,nb.float32(0))
            st[0,j,i]=min(max(n0,nb.float32(0)),s0[0,j,i]); st[1,j,i]=min(max(n1,nb.float32(0)),s0[1,j,i])
a1,b1=np.zeros((2,ny,nx),"f4"),np.zeros((2,ny,nx),"f4"); t=time.time()
for _ in range(100): step_numpy(a1,b1)
print("numpy ms/step",(time.time()-t)*10)
a2,b2=np.zeros((2,ny,nx),"f4"),np.zeros((2,ny,nx),"f4"); W=[np.zeros((2,ny,nx),"f4") for _ in range(3)]
g=lambda: step_nb(a2,b2,*W,s0,s1,fx,fy,E,P,area[:,0],dx[:,0],dy,dt,kvf,mask)
t=time.time(); g(); print("numba compile s",time.time()-t); t=time.time()
for _ in range(99): g()
print("numba ms/step",(time.time()-t)*1000/99,"numpy vs numba",abs(a1-a2).max()/a1.max())
