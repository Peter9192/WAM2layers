"""Prototype of flow.py: from a forcing dataset to an output dataset."""
import numpy as np, xarray as xr
import moves as plain
from moves import make_moves

PLACES = ("found", "edge", "appeared", "vanished", "tagged")

RADIUS = 6.371e6  # m
METRES = np.deg2rad(1) * RADIUS  # per degree of latitude. One earth for winds and areas; base has 111089.56, 0.1% less

def old_forcing(files):
    ds = xr.concat([xr.open_dataset(f).drop_vars(["latitude_bnds","longitude_bnds"], errors="ignore").load() for f in files], "time") if isinstance(files, list) else files
    two = lambda n: xr.concat([ds[n+"_lower"], ds[n+"_upper"]], "layer").transpose("time","layer",...).astype(float)
    return xr.Dataset(dict(water=two("s"), east=two("fx"), north=two("fy"), rain=ds.precip.astype(float), evaporation=ds.evap.astype(float)))

class Flow:
    def __init__(self, forcing, mixing=3, longest_step=600):
        self.f, self.mixing, self.longest = forcing, mixing, longest_step
        lat, lon = forcing.latitude.values.astype(float), forcing.longitude.values.astype(float)
        size = [abs(x[1]-x[0]) if len(x) > 1 else None for x in (lat, lon)]  # one row or column: square cells
        dlat, dlon = size[0] or size[1], size[1] or size[0]
        r = np.deg2rad
        self.wraps = bool(abs(len(lon)*dlon - 360) < dlon/2)
        self.area = (r(dlon)*RADIUS**2*(np.sin(r(np.minimum(lat+dlat/2,90)))-np.sin(r(np.maximum(lat-dlat/2,-90)))))[:,None]
        self.dy = dlat*METRES
        edges = np.append(lat+dlat/2, lat[-1]-dlat/2)
        self.dx = (dlon*METRES*np.maximum(np.cos(r(np.clip(edges,-90,90))),0))[:,None]
        d = np.diff(forcing.time.values)
        self.seconds = np.array([x/np.timedelta64(1,"s") if isinstance(x,np.timedelta64) else x.total_seconds() for x in d])
        self.v = {n: forcing[n].values for n in ("water","east","north","rain","evaporation")}
        self.steps_done = 0; self.held = 0.0

    def sides(self, i):
        e, n = self.v["east"][i], self.v["north"][i]
        if self.wraps: e = np.concatenate([e[...,-1:], e, e[...,:1]], -1)
        else: e = np.pad(e, [(0,0),(0,0),(1,1)], mode="edge")
        n = np.pad(n, [(0,0),(1,1),(0,0)], mode="edge")
        s = -(n[:,1:]+n[:,:-1])/2*self.dx
        return (e[...,1:]+e[...,:-1])/2*self.dy, s

    def moves(self, i):
        """The steps between input times i and i + 1. Halved until no wind is held back, at most 16 times as many."""
        T = self.seconds[i]; first = parts = int(np.ceil(T/self.longest))
        w0, w1 = self.v["water"][i]*self.area, self.v["water"][i+1]*self.area
        (e0,s0),(e1,s1) = self.sides(i), self.sides(i+1)
        rain, evap = (self.v[n][i+1]*self.area for n in ("rain","evaporation"))
        mix = lambda a,b,x: a+(b-a)*x
        while True:
            dt, out = T/parts, []
            for j in range(parts):
                m = (j+.5)/parts
                try: out.append(make_moves(mix(w0,w1,j/parts), mix(w0,w1,(j+1)/parts), mix(e0,e1,m)*dt, mix(s0,s1,m)*dt, rain*dt, evap*dt, self.mixing, dt, self.wraps))
                except ValueError:
                    if parts >= 16*first: raise
                    break
                if out[-1].held_back and parts < 16*first: break
            else:
                self.steps_done += parts; self.held = max(self.held, max(x.held_back for x in out))
                return out
            parts *= 2

    def track(self, rain=None, evaporation=None, engine=plain, cache=None):
        """tag [time or 1, M, N, T] numpy; multiplies the rain at the same label."""
        back = rain is not None; tag = rain if back else evaporation
        n = len(self.seconds); at = lambda i: tag[i+1] if len(tag) > 1 else tag[0]
        state = np.zeros(self.v["water"].shape[1:]+tag.shape[-1:]); total = {k: np.zeros(state.shape[1:]) for k in PLACES}
        step = engine.backward if back else engine.forward
        for i in (reversed(range(n)) if back else range(n)):
            steps = cache[i] if cache else self.moves(i)
            for m in (reversed(steps) if back else steps): state = step(m, state, at(i), total)
        end = self.v["water"][0]*self.area
        total["in_air"] = state*end[...,None] if back else state
        return total

def budget(o):
    t = o["tagged"].sum(); r = {k: float(v.sum()/t) for k,v in o.items() if k!="tagged"}
    r["unexplained"] = r.get("appeared",0)-r.get("vanished",0)
    r["sum-1"] = r["found"]+r["edge"]+r["in_air"]+r["unexplained"]-1
    return r
