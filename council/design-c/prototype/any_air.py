"""The toolmaker's script on the prototype: foreign data, several tags, CMIP6, wrong units and signs."""

import numpy as np
import xarray as xr
from moves import follow
from recipe import DataError, Recipe, cmip6, era5, humidity, open_weather, to_layers
from weather import DATA, all_moves, stored

kvf = lambda net: 3 * abs(net)  # noqa: E731
TWO = [1, lambda ps: 0.72878581 * ps + 7438.803223, 0]  # as in base
day = xr.open_mfdataset(f"{DATA}/era5_pl/*.nc").load()


def disguise(day):
    data = xr.Dataset({
        "hus": (day.q * 1000).assign_attrs(units="g/kg"), "ua": day.u, "va": day.v,
        "huss": humidity(day.d2m, day.sp), "uas": day.u10, "vas": day.v10,
        "ps": (day.sp / 100).assign_attrs(units="hPa"), "prw": day.tcw,
        "pr": (day.tp * 24000).assign_attrs(units="mm/day"),
        "hfls": (-day.e * 1000 * 2.45e6 / 3600).assign_attrs(units="W/m2"),
    }).assign_coords(longitude=day.longitude + 360).isel(latitude=slice(None, None, -1))  # fmt: skip
    return data.rename(latitude="lat", longitude="lon", level="plev").convert_calendar("noleap")


recipe = Recipe(q="hus", u="ua", v="va", rain="pr", surface_pressure="ps", total_water="prw", evaporation="hfls",
                surface=dict(q="huss", u="uas", v="vas"))  # fmt: skip


def box(grid, west, south, east, north):
    """Which part of each cell is in the box."""
    def part(x, low, high, half=0.125):
        return (np.minimum(x + half, high) - np.maximum(x - half, low)).clip(0) / (2 * half)
    return np.outer(part(grid.latitude.values, south, north), part(grid.longitude.values, west, east))


def trace(w, tags, first=12, step=600):
    """Rain between `first` and 23 h, followed back."""
    moves, area, held = all_moves(w, kvf, step)
    n = round(3600 * w.get("hours", 1) / step)
    k = first / w.get("hours", 1) * n
    out = follow(moves, lambda i: tags * (i >= k), backward=True)
    return out | {"area": area, "held": held}


def misplaced(a, b):
    return abs(a / a.sum() - b / b.sum()).sum() / 2


def gone(w, hours=11):
    """Unexplained water that disappears, added up per column over some hours, as a part of all water."""
    moves, _, _ = all_moves(w, kvf, 600)
    n = round(hours * 6)
    rest = np.array([m.unexplained.sum(0) for m in moves])
    rest = rest[: len(rest) // n * n].reshape(-1, n, *rest.shape[1:]).sum(1)
    return -np.minimum(rest, 0).sum() / moves[0].before.sum() / len(rest)


known, same = (to_layers(open_weather(d, r), TWO) for d, r in ((day, era5), (disguise(day), recipe)))
theirs = stored("2020-01-01")
print("1. against the layers that base stored:", {k: f"{abs(known[k] - theirs[k]).max() / abs(theirs[k]).max():.1e}" for k in ("water", "fx", "fy", "rain", "evaporation")})
tags = np.stack([box(day, 2, 47, 8, 53), box(day, 2, 47, 5, 53), box(day, 5, 47, 8, 53)])
a, b = trace(known, tags), trace(same, tags)
print("2. disguised: largest difference of the map", abs(a["to ground"] - b["to ground"]).max() / a["to ground"].max())
whole, west, east = a["to ground"]
print("   halves:", abs(west + east - whole).max() / whole.max(), " tagged, million m3:", (a["tagged"].sum((-1, -2)) / 1e9).round(2), f"held back {a['held']:.2%}")
print("   budget - 1:", sum(a[k].sum() for k in ("to ground", "edge", "in air", "unexplained")) / a["tagged"].sum() - 1)

print("3. mistakes in the data. Refused by the check of units and sizes?")
names = [n for n in disguise(day).data_vars]
for factor in (1000, 1e-3, 100, 0.01, 86400, 1 / 86400, 24, 1 / 24, -1):
    refused = []
    for n in names:
        d = disguise(day)
        d[n] = (d[n] * factor).assign_attrs(d[n].attrs)
        try:
            open_weather(d, recipe)
        except DataError as error:
            assert n in str(error), error
            refused.append(n)
    print(f"   x {factor:<8.3g} missed: {[n for n in names if n not in refused]}")

print("4. can the unexplained water find what the sizes miss? 11 h, per column")
good = gone(known)
print(f"   right {good:.1%}")
for name, change in {
    "v reversed": dict(fy=-known["fy"]), "u reversed": dict(fx=-known["fx"]),
    "north and south swapped, in all but the grid": {k: known[k][..., ::-1, :] for k in ("water", "fx", "fy", "rain", "evaporation")},
    "rain x 24": dict(rain=known["rain"] * 24), "rain / 24": dict(rain=known["rain"] / 24), "no rain": dict(rain=0 * known["rain"]),
    "evaporation reversed": dict(evaporation=0 * known["evaporation"], rain=known["rain"] + known["evaporation"]),
}.items():  # fmt: skip
    try:
        print(f"   {name}: {gone(known | change):.1%}")
    except ValueError as error:
        print(f"   {name}: stopped, {error}")

print("5. CMIP6: ERA5 written as CMIP does. States every 6 h, 3-hourly means with the label in the middle")
states = disguise(day.isel(time=slice(0, 19, 6))).drop_vars(["pr", "hfls", "prw"])
hourly = disguise(day)[["pr", "hfls"]].isel(time=slice(1, 19))  # the hours that end at 1, 2, ... 18 h
means = hourly.coarsen(time=3).mean()  # labels at 2, 5, ... h
means = means.assign_coords(time=means.time + (xr.date_range("2000-01-01", periods=2, freq="-30min")[1] - xr.date_range("2000-01-01", periods=1)[0]))
for n in hourly.data_vars:
    means[n].attrs = hourly[n].attrs
as_cmip = to_layers(open_weather([states, means], cmip6), TWO)

# The truth: the same six-hourly weather, prepared by base's own ERA5 code, with the rain added up by hand
pick = lambda k: theirs[k][:19:6]  # noqa: E731
thirds = lambda x: x[1:19].reshape(6, 3, 41, 41).mean(1) / 3.6  # m per hour to kg m-2 s-1  # noqa: E731
over = lambda x: np.concatenate([x[:1], x.reshape(3, 2, 41, 41).mean(1)])  # noqa: E731
net = thirds(-day.e.values)
truth = dict(water=pick("water"), fx=pick("fx"), fy=pick("fy"), rain=over(thirds(day.tp.values) + np.maximum(-net, 0)), evaporation=over(np.maximum(net, 0)),
             grid=known["grid"], hours=6)  # fmt: skip
one = box(day, 2, 47, 8, 53)
t = trace(truth, one, first=6)
c = trace(as_cmip, one, first=6)
print(f"   map of CMIP recipe against base's ERA5, 6-hourly: {misplaced(c['to ground'], t['to ground']):.2%} misplaced, tagged rain {c['tagged'].sum() / t['tagged'].sum() - 1:.1e}")
without = to_layers(open_weather(disguise(day), Recipe(**{**recipe.__dict__, "total_water": None})), TWO)
print(f"   (hourly, the total water correction alone: {misplaced(trace(without, one)['to ground'], a['to ground'][0]):.2%})")
for name, change in {"south wind reversed (as main did)": dict(fy=-as_cmip["fy"]), "rain one interval late": dict(rain=np.roll(as_cmip["rain"], 1, 0))}.items():
    x = trace(as_cmip | {k: np.nan_to_num(v) for k, v in change.items()}, one, first=6)
    print(f"   {name}: {misplaced(x['to ground'], t['to ground']):.1%} misplaced, tagged {x['tagged'].sum() / t['tagged'].sum() - 1:+.0%}")
print(f"   unexplained in 12 h: {gone(as_cmip | {k: np.nan_to_num(as_cmip[k]) for k in ('rain', 'evaporation')}, 12):.1%}, south wind reversed {gone(as_cmip | {'fy': -as_cmip['fy'], 'rain': np.nan_to_num(as_cmip['rain'])}, 12):.1%}")
print(f"   6-hourly instead of hourly weather: {misplaced(t['to ground'], trace({k: (v[:19] if isinstance(v, np.ndarray) else v) for k, v in known.items()}, one, first=6)['to ground']):.1%} misplaced")

print("   other days: right, v reversed, u reversed")
for date in ("2022-08-31", "1979-07-01"):
    w = stored(date)
    print("  ", date, *(f"{gone(w | c):.1%}" for c in ({}, dict(fy=-w["fy"]), dict(fx=-w["fx"]))))
print("6. already in layers, forward: Lake Volta")
w = stored("1979-07-01")
moves, area, held = all_moves(w, kvf, 600)
lake = np.nan_to_num(xr.open_dataarray(DATA / "region_lake_volta.nc").values)
out = follow(moves, lambda i: lake * (i < 72))
print("  ", {k: round(float(v.sum() / out["tagged"].sum()), 4) for k, v in out.items()}, f"held back {held:.2%}")

print("7. the same ERA5 recipe on model levels, against the column that base stored")
files = xr.open_mfdataset(f"{DATA}/era5/*.nc", compat="override").load()
print("   units of the levels:", repr(files.level.attrs.get("units")), "and", repr(day.level.attrs.get("units")))
ml, theirs = to_layers(open_weather(files, era5), TWO), stored("2022-08-31")
print("  ", {k: f"{abs(ml[k].sum(1) - theirs[k].sum(1)).max() / abs(theirs[k].sum(1)).max():.1e}" for k in ("water", "fx", "fy")}, f"rain {abs(ml['rain'] - theirs['rain']).max() / theirs['rain'].max():.1e}")
