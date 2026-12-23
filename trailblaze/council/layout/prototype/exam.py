"""Known answers in made-up weather, repeated with one line of the model broken. python exam.py"""
import sys, time
from pathlib import Path
from types import ModuleType, SimpleNamespace
import numpy as np, xarray as xr
sys.path.insert(0, "/home/peter/wam2layers/council/designs/C/prototype")
HERE = Path(__file__).parent
MISTAKES = [
    ("on and back swapped", "moves", "on, back = np.maximum(rest, 0), np.maximum(-rest, 0)", "on, back = np.maximum(-rest, 0), np.maximum(rest, 0)"),
    ("no wind back", "moves", "real_back = on * np.minimum(may_give, next_takes), back *", "real_back = on * np.minimum(may_give, next_takes), 0 * back *"),
    ("rain halved", "moves", "rains = held * ", "rains = held / 2 * "),
    ("rain from the lowest layer", "moves", "rains = held * np.divide(rain, column,", "rains = column * (np.arange(len(held)) == 0)[:, None, None] * np.divide(rain, column,"),
    ("evaporation on top", "moves", "evaporates[0] = evaporation", "evaporates[-1] = evaporation"),
    ("evaporation halved", "moves", "evaporates[0] = evaporation", "evaporates[0] = evaporation / 2"),
    ("no wind limit", "moves", "if (out > give).any() or (into > take).any():", "if False:"),
    ("limit on giving only", "moves", "np.minimum(may_give, next_takes), back * np.minimum(next_gives, may_take)", "may_give, back * next_gives"),
    ("exchange turned", "moves", "up, down = np.maximum(-net, 0), np.maximum(net, 0)", "up, down = np.maximum(net, 0), np.maximum(-net, 0)"),
    ("no limit on the exchange", "moves", "net = np.clip(net, -room, room)", "room = np.maximum(room, abs(net))"),
    ("no mixing", "moves", "else mixing * abs(net)", "else 0 * net"),
    ("no limit on mixing", "moves", "swap = np.minimum(swap, room - abs(net))", "swap = swap * 1"),
    ("middle layers mix twice", "moves", "room[1:-1] /= 2", "room[1:-1] /= 1"),
    ("unexplained hidden", "moves", "np.maximum(rest, 0), np.maximum(-rest, 0), blocked", "0 * rest, 0 * rest, blocked"),
    ("vanished water takes its tag", "moves", "cells, ground, edge = carry(moves, part(kg, moves.before - moves.vanished), tag)", "cells, ground, edge = carry(moves, part(kg, moves.before), tag)"),
    ("backward: wrong water", "moves", "earlier = part(cells, moves.before - moves.vanished)", "earlier = part(cells, moves.after)"),
    ("backward: rain not swapped", "moves", "self.evaporation, self.rain, self.edge_in", "self.rain, self.evaporation, self.edge_in"),
    ("backward: vanished not booked", "moves", 'books["vanished"] +=', 'books["edge"] += 0 *'),
    ("edge lost", "moves", 'result["edge"] = -moves.edge_out', 'result["edge"] = -0 * moves.edge_out'),
    ("south wind turned", "flow", "s = -(n[:,1:]+n[:,:-1])", "s = (n[:,1:]+n[:,:-1])"),
    ("south wind halved", "flow", "s = -(n[:,1:]+n[:,:-1])/2", "s = -(n[:,1:]+n[:,:-1])/4"),
    ("east wind halved", "flow", "(e[...,1:]+e[...,:-1])/2*self.dy", "(e[...,1:]+e[...,:-1])/4*self.dy"),
    ("cell area ignored", "flow", '(self.v[n][i+1]*self.area for n', '(self.v[n][i+1]*self.area.mean() for n'),
    ("rain of the next hour", "flow", '(self.v[n][i+1]*self.area for n', '(self.v[n][min(i+2, len(self.seconds))]*self.area for n'),
    ("tag of the wrong hour", "flow", "at = lambda i: tag[i+1]", "at = lambda i: tag[i]"),
    ("no short steps", "flow", "if out[-1].held_back and parts < 16*first: break", "pass"),
    ("wind of the start of the hour", "flow", "m = (j+.5)/parts", "m = 0"),
    ("east and west not joined", "flow", "self.wraps = bool(", "self.wraps = 0*bool("),
    ("backward: first step first", "flow", "in (reversed(steps) if back else steps)", "in (steps)"),
    ("in the air at the wrong end", "flow", 'end = self.v["water"][0]', 'end = self.v["water"][-1]'),
]
def load(file=None, old=None, new=None):
    for name in ("moves", "flow"):
        text = (HERE/f"{name}.py").read_text()
        if name == file:
            assert text.count(old) == 1, f"{old!r} is not (or more than once) in {name}.py: repair the exam"
            text = text.replace(old, new)
        m = sys.modules[name] = ModuleType(name); exec(compile(text, name, "exec"), m.__dict__)
    return SimpleNamespace(**vars(sys.modules["moves"]), **{k:v for k,v in vars(sys.modules["flow"]).items() if k in ("Flow","budget","METRES")})

def step(f,x,state,tag):
    b={k:np.zeros(tag.shape) for k in ("found","edge","appeared","vanished","tagged")}; return f(x,state,tag,b),b
def close(a, b, within=1e-9):
    a, b = np.asarray(a,float), np.asarray(b,float); assert abs(a-b).max() <= within*max(abs(b).max(),1e-300), f"{a.ravel()[:4]} instead of {b.ravel()[:4]}"
def made_up(hours=24, lat=np.arange(2,-2.1,-.5), lon=np.arange(0,20.1,.5), layers=1, **v):
    shape=(hours+1,layers,len(lat),len(lon)); full=lambda x:np.array(np.broadcast_to(np.asarray(x,float),shape)); w=full(v.get("water",20.))
    d=("time","layer","latitude","longitude"); flat=lambda n:np.array(np.broadcast_to(np.asarray(v.get(n,0.),float),(hours+1,len(lat),len(lon))))
    return xr.Dataset(dict(water=(d,w),east=(d,w*full(v.get("u",0))),north=(d,w*full(v.get("v",0))),rain=(d[:1]+d[2:],flat("rain")),evaporation=(d[:1]+d[2:],flat("evaporation"))),
        dict(time=np.datetime64("2000-01-01","ns")+np.arange(hours+1)*np.timedelta64(1,"h"),latitude=lat,longitude=lon))

def paper(m):
    "8 kg; a quarter moves on per step, in four directions: 4.5, 3, 0.5"
    for axis, sign in ((1,1),(1,-1),(2,1),(2,-1)):
        w=np.full((1,9,9),8.); e,s=np.zeros((1,9,10)),np.zeros((1,10,9)); (s if axis==1 else e)[:]=2*sign
        x=m.make_moves(w,w,e,s,np.zeros((9,9)),np.zeros((9,9)))
        kg=np.zeros((1,9,9,1)); kg[0,4,4]=8
        for _ in range(2): kg,_o=step(m.forward,x,kg,np.zeros((9,9,1)))
        got=np.moveaxis(kg[0,...,0],axis-1,0)[:,4]; close(got[4:7] if sign>0 else got[4:1:-1],[4.5,3,.5])
def column(m):
    "Two layers of still air: evaporation below, rain from both, exchange and mixing (B's case)"
    w=np.full((2,1,1),10.); x=m.make_moves(w,w,np.zeros((2,1,2)),np.zeros((2,2,1)),np.ones((1,1)),np.ones((1,1)),3)
    kg=np.zeros((2,1,1,1)); rain=low=high=out=0
    for _ in range(20):
        kg,o=step(m.forward,x,kg,np.ones((1,1,1))); rain+=o["found"].sum()
        up,down=low*2/10,high*1.5/10; out+=(low+high)*.05; low,high=low*.95-up+down+1,high*.95+up-down
    close([kg[0].sum(),kg[1].sum(),rain],[low,high,out])
def leak(m):
    "1 kg per step appears in 10 kg: when it rains after four steps, 4/14 is unexplained"
    z=np.zeros((1,1)); c=np.zeros((1,1,1,1)); t={}
    for k in (4,3,2,1,0):
        x=m.make_moves(np.full((1,1,1),10.+k),np.full((1,1,1),11.+k),np.zeros((1,1,2)),np.zeros((1,2,1)),z+(k==4),z)
        c,o=step(m.backward,x,c,np.ones((1,1,1)))
        for n,v in o.items(): t[n]=t.get(n,0)+v.sum()
    close([t["appeared"]-t["vanished"],10*c.sum()],[4/14,10/14])
def puff(m):
    "Water goes as far as the wind blows, 1 degree at most 1.5% off, also when an hour's wind crosses more than a cell"
    lat=np.arange(56,43.9,-.5)
    for u,v in ((0,20.),(20,0),(0,-20.),(-20.,0)):
        lon=np.arange(0,30.1,.5); ds=made_up(12,lat,lon,u=u*(np.arange(13)[:,None,None,None]/12),v=v*(np.arange(13)[:,None,None,None]/12),evaporation=1e-5*(np.arange(13)[:,None,None]==1))
        tag=np.zeros((1,len(lat),len(lon),1)); tag[0,12,30]=1
        fl=m.Flow(ds,longest_step=3600); assert len(fl.moves(11)) > 1; o=fl.track(evaporation=tag); kg=o["in_air"][0,...,0]; close(kg.sum()+o["edge"].sum(),1e-5*3600*fl.area[12,0],1e-9)
        # wind grows linearly; over the hours 1 to 12 it is 6.5/6 on average, plus the first half hour
        far=np.mean([(12**2-s**2)/2/12 for s in np.linspace(0,1,101)])*3600
        dy=(kg*lat[:,None]).sum()/kg.sum()-50; dx=((kg*(lon-15)).sum(1)*np.cos(np.deg2rad(lat))).sum()/kg.sum()
        close([dy if v else dx],[(v or u)*far/m.METRES],.015)
def both_ways(m):
    "Rough weather that doesn't close: nothing is negative, all water has an address, both directions agree"
    r=np.random.default_rng(1)
    for L,wraps,most in ((1,False,1),(2,True,1),(5,False,1),(5,False,-1)):
        w=[10**r.uniform(-2,1,(L,6,8)) for _ in range(6)]; xs=[]
        for a,b in zip(w,w[1:]):
            size=10**r.uniform(-2,most); s=r.normal(0,size,(L,7,8)); e=r.normal(0,size,(L,6,9))
            if wraps: e[...,-1]=e[...,0]
            xs.append(m.make_moves(a,b,e,s,r.uniform(0,.4,(6,8))*np.minimum(a,b).sum(0),r.uniform(0,.4,(6,8))*b[0],3,wraps=wraps))
        for x in xs:
            all_out=sum((on+np.roll(back,1,a) for a,on,back in x.between.values()),x.edge_out+x.rain+x.vanished); all_in=sum((back+np.roll(on,1,a) for a,on,back in x.between.values()),x.edge_in+x.evaporation+x.appeared)
            top=x.before.max(); assert (x.before-all_out).min()>-1e-9*top and (x.after-all_in).min()>-1e-9*top, "a cell gives or receives too much"
            close(x.before-all_out+all_in,x.after); assert min(x.appeared.min(),x.vanished.min(),x.mixing.min() if hasattr(x,"mixing") else 0)>=0
        A,B=np.zeros((2,6,8,1)); A[:3]=1; B[:,4:]=1; kg=c=np.zeros((L,6,8,1)); there=0; t={}
        for x in xs: kg,o=step(m.forward,x,kg,A); there+=(o["found"]*B).sum();
        for x in xs[::-1]:
            c,o=step(m.backward,x,c,B)
            for n,v in o.items(): t[n]=t.get(n,0)+v
        close((t["found"]*A).sum(),there)
        close(sum(t[k].sum() for k in("found","edge","appeared"))-t["vanished"].sum()+(c*w[0][...,None]).sum(),t["tagged"].sum())
def whole_run(m):
    "The same through Flow: rough water and wind that change within the hour, three layers"
    r=np.random.default_rng(2); n=lambda size:size*r.uniform(-1,1,(7,3,8,9))
    ds=made_up(6,np.arange(50,46,-.5),np.arange(0,4.5,.5),3,water=6+n(5),u=n(25),v=n(25),rain=abs(n(1e-3)[:,0]),evaporation=abs(n(1e-3)[:,0]))
    A,B=np.zeros((2,1,8,9,1)); A[:,:3]=1; B[:,:,4:]=1; fl=m.Flow(ds); f=fl.track(evaporation=A); b=fl.track(rain=B)
    close((f["found"]*B[0]).sum(),(b["found"]*A[0]).sum()); close([m.budget(f)["sum-1"]+1,m.budget(b)["sum-1"]+1],[1,1])
def rain_in(m):
    "Tagged rain is the rain in the data, label for label, in cells of the right size; still in the air: known"
    lat=np.arange(70,39.9,-1.); ds=made_up(6,lat,np.arange(0,5.),water=20,rain=1e-4*np.arange(7)[:,None,None],evaporation=1e-4*np.arange(7)[:,None,None])
    tag=np.zeros((7,31,5,1)); tag[3:5]=1; fl=m.Flow(ds); o=fl.track(rain=tag)
    a=np.deg2rad(1)*6.371e6**2*(np.sin(np.deg2rad(lat+.5))-np.sin(np.deg2rad(lat-.5)))
    close(o["tagged"][:,0,0],1e-4*7*3600*a); b=m.budget(o); close([b["sum-1"]+1],[1]);
    # still air: the part that was there before is exp(-sum of rain / water), for each hour of rain
    r=1e-4*3600*np.arange(7)/20; alive=[(np.exp(-r[1:k].sum())*(1-np.exp(-r[k]))/r[k])*r[k] for k in (3,4)]
    close([o["in_air"].sum()/o["tagged"].sum()],[sum(alive)/r[3:5].sum()],.01)
def globe(m):
    "Around the earth: what leaves in the east comes in from the west; nothing goes over the edge"
    lon=np.arange(0,360,10.); ds=made_up(24,np.arange(5,-5.1,-5.),lon,u=30.,evaporation=1e-5)
    tag=np.zeros((1,3,36,1)); tag[0,:,33:]=1; o=m.Flow(ds,longest_step=3600).track(evaporation=tag); assert o["edge"].sum()==0 and o["in_air"][0,:,2].sum()>1e-3*o["in_air"].sum()
def errors(m):
    "Noise in the water changes nothing; missing evaporation stays visible, with its size"
    E=8/86400; r=np.random.default_rng(0); res=[]
    for noise,part in ((0,1),(.4,1),(0,.5)):
        n=noise*r.normal(size=(73,1,9,41)); ds=made_up(72,water=20+n,rain=E,evaporation=E*part); ds["east"]=ds.east*0+20*5.
        tag=np.zeros((73,9,41,1)); tag[61:,2:7,28:34]=1; res.append(m.budget(m.Flow(ds,longest_step=1200).track(rain=tag)))
    clean,noisy,half=res; assert abs(clean["unexplained"])<1e-9 and abs(noisy["found"]-clean["found"])<.01 and abs(noisy["unexplained"])<.01, noisy
    close([half["found"],half["unexplained"]],[clean["found"]/2,clean["found"]/2],.03)
CASES=[paper,column,leak,puff,both_ways,whole_run,rain_in,globe,errors]
def failing(m):
    out=[]
    for c in CASES:
        try: c(m)
        except (AssertionError,ValueError,FloatingPointError,IndexError) as e: out.append((c.__name__,str(e)[:90]))
    return out
if __name__=="__main__":
    np.seterr(all="ignore"); t=time.perf_counter(); m=load()
    for c in CASES:
        t1=time.perf_counter(); f=[x for x in failing(m) if 0];
        try: c(m); r="ok"
        except AssertionError as e: r=f"FAILS {e}"
        print(f"{c.__name__:12}{r} {time.perf_counter()-t1:.2f} s")
    missed=0
    for name,*change in MISTAKES:
        n=[c for c,_ in failing(load(*change))]; missed+=not n; print(f"{name:32}{', '.join(n) or 'NOBODY'}",flush=True)
    print(missed,"of",len(MISTAKES),"missed",f"{time.perf_counter()-t:.0f} s")
