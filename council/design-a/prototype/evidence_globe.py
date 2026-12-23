"""A small made-up globe: turning it round must turn the answer round, also near the poles."""
from wings import *

rng = np.random.default_rng(1)
w = made_up(20.0, layers=2, latitude=np.arange(90, -91, -5.0), longitude=np.arange(-180, 180, 5.0)).isel(time=slice(0, 13))
noise = lambda size: size * xr.DataArray(rng.normal(size=w.water.shape), dims=w.water.dims, coords=w.water.coords)
w = w.assign(water=w.water + noise(2), east=200 + noise(50), north=noise(50),
             rain=1e-4 + 0 * w.rain, evaporation=1e-4 + 0 * w.rain)
tag = region([-30, 40, 0, 60], w)
flow = Flow(w)
a = flow.track(evaporation=tag, total=True).rain
turned = w.roll(longitude=30, roll_coords=False)
b = track(turned, evaporation=tag.roll(longitude=30, roll_coords=False), total=True).rain
print("most splits per hour", max(flow.splits.values()), "| difference after turning",
      float(abs(a.roll(longitude=30, roll_coords=False) - b).max() / a.max()),
      "| rained out", float(kg(a) / kg(flow.track(evaporation=tag, total=True).tagged)))
