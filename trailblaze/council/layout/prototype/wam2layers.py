"""Prototype of the public names of LAYOUT.md, on top of moves.py and flow.py. Enough to run the scripts."""
import numpy as np, xarray as xr
import flow as _flow
from flow import METRES, old_forcing
import moves as _moves
from moves import PROCESSES, make_moves

NEW = ("water", "east", "north", "rain", "evaporation")
OLD = {"s_lower", "s_upper", "fx_lower", "fx_upper", "fy_lower", "fy_upper", "precip", "evap"}


def open_forcing(data):
    if not isinstance(data, xr.Dataset): data = xr.open_dataset(data)
    if set(NEW) <= set(data): return data.load()
    missing = OLD - set(data)
    if missing: raise ValueError(f"The forcing has no {', '.join(sorted(missing))}")
    return old_forcing(data.load())


def region(what, grid):
    """Part of each cell, 0 to 1 [latitude, longitude]: box [west, south, east, north], mask file or array."""
    lat, lon = grid.latitude, grid.longitude
    if isinstance(what, (list, tuple)):
        w, s, e, n = what
        inside = (lon >= w) & (lon <= e) if w <= e else (lon >= w) | (lon <= e)
        return ((lat >= s) & (lat <= n) & inside).astype(float).transpose("latitude", "longitude")
    mask = what if isinstance(what, xr.DataArray) else xr.open_dataarray(what)
    return mask.fillna(0).astype(float).reindex_like(xr.Dataset(coords=dict(latitude=lat, longitude=lon)), method="nearest", tolerance=1e-3)


def during(forcing, start=None, stop=None):
    """1 for the intervals between start and stop. A label is the end of its interval, so start itself isn't one."""
    t = forcing.time
    first, last = (np.datetime64(x) if x is not None else None for x in (start, stop))
    keep = xr.ones_like(t, dtype=float)
    if first is not None: keep = keep * (t > first)
    if last is not None: keep = keep * (t <= last)
    return keep


def made_up(hours=24, latitude=(0.0,), longitude=np.arange(10.0), water=20.0, east=0.0, north=0.0, rain=0.0, evaporation=0.0, every=1):
    """Weather from numbers: winds in m/s, water in kg m-2 per layer (a list gives layers), rain and evaporation in kg m-2 s-1."""
    n = hours // every + 1; lat, lon = np.atleast_1d(latitude), np.asarray(longitude)
    layers = lambda x: np.atleast_1d(np.asarray(x, float))
    L = max(len(layers(x)) for x in (water, east, north)); shape = (n, L, len(lat), len(lon))
    full = lambda x: np.broadcast_to(layers(x)[None, :, None, None], shape).copy()
    w = full(water); d = ("time", "layer", "latitude", "longitude")
    flat = lambda x: np.broadcast_to(np.asarray(x, float), shape[:1] + shape[2:]).copy()
    return xr.Dataset(dict(water=(d, w), east=(d, w * full(east)), north=(d, w * full(north)), rain=(d[:1] + d[2:], flat(rain)), evaporation=(d[:1] + d[2:], flat(evaporation))),
                      dict(time=np.datetime64("2000-01-01", "ns") + np.arange(n) * np.timedelta64(every, "h"), latitude=lat, longitude=lon))


class Flow(_flow.Flow):
    def __init__(self, forcing, mixing=3, longest_step=600, keep=False):
        super().__init__(forcing, mixing, longest_step)
        self.forcing, self.keep, self._kept = forcing, keep, {}

    def moves(self, i):
        if i in self._kept: return self._kept[i]
        out = super().moves(i)
        if self.keep: self._kept[i] = out
        return out

    def track(self, rain=None, evaporation=None, air=None, every=None, engine=_moves):
        if rain is not None and evaporation is not None: raise ValueError("Track rain or evaporation, not both: one goes back, the other forward")
        back = rain is not None; tag = rain if back else evaporation
        names = None
        if isinstance(tag, dict): names = list(tag); tag = xr.concat(list(tag.values()), "tag").assign_coords(tag=names)
        f = self.forcing; order = ("time", "latitude", "longitude"); grid = f.rain
        extra = [d for x in (tag, air) if isinstance(x, xr.DataArray) for d in x.dims if d not in (*order, "layer")][:1]
        coord = next((x[d] for d in extra for x in (tag, air) if isinstance(x, xr.DataArray) and d in x.coords), None)
        def array(x, dims, like):
            x = xr.DataArray(x) if not isinstance(x, xr.DataArray) else x
            x = x * xr.ones_like(like) if extra else (x * xr.ones_like(like)).expand_dims("_", -1)
            return x.transpose(*dims, *(extra or ["_"])).values
        tag = array(0.0 if tag is None else tag, order, grid)
        n, a = len(self.seconds), self.area[..., None]
        water = self.v["water"]
        state = np.zeros((*water.shape[1:], tag.shape[-1]))
        if air is not None:
            state = array(air, ("layer", *order[1:]), f.water[0].drop_vars("time")) * a
            if back: state = state / (water[-1] * self.area)[..., None]
        maps = {k: np.zeros((n, *tag.shape[1:])) if every else np.zeros(tag.shape[1:]) for k in ("found", "edge", "appeared", "vanished", "tagged")}
        for i in reversed(range(n)) if back else range(n):
            books = {k: v[i] if every else v for k, v in maps.items()}
            for m in reversed(self.moves(i)) if back else self.moves(i):
                state = (engine.backward if back else engine.forward)(m, state, tag[i + 1], books)
        end = state * (water[0] * self.area)[..., None] if back else state
        if air is not None and not back: maps["tagged"][0 if every else ...] += array(air, ("layer", *order[1:]), f.water[0].drop_vars("time")).sum(0) * a
        d = (*order[1:], *(extra or ["_"])); t = ("time",) if every else ()
        out = xr.Dataset({k: (t + d, v / a) for k, v in maps.items()} | {"in_air": (("layer", *d), end / a)}, dict(latitude=f.latitude, longitude=f.longitude, area=(("latitude", "longitude"), self.area * np.ones(grid.shape[-1]))))
        if every: out = out.assign_coords(time=f.time[1:]).resample(time=every, label="right", closed="right").sum()
        if coord is not None: out = out.assign_coords({extra[0]: coord})
        return (out if extra else out.squeeze("_")).assign_attrs(mixing=str(self.mixing), longest_step=self.longest, direction="backward" if back else "forward")


def track(forcing, rain=None, evaporation=None, air=None, mixing=3, longest_step=600, every=None, engine=_moves):
    return Flow(forcing, mixing, longest_step).track(rain, evaporation, air, every, engine)


def budget(output):
    """Totals in kg, per tag."""
    kg = xr.Dataset({k: (output[k] * output.area).sum([d for d in ("time", "layer", "latitude", "longitude") if d in output[k].dims]) for k in ("tagged", "found", "edge", "in_air", "appeared", "vanished")})
    return kg.assign(unexplained=kg.appeared - kg.vanished)


def misplaced(a, b):
    """Part of the water that lies elsewhere in the other map, after giving both the same total."""
    a, b = ((x.found * x.area).values.ravel() if isinstance(x, xr.Dataset) else np.ravel(x) for x in (a, b))
    return float(abs(a / a.sum() - b / b.sum()).sum() / 2)
