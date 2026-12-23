"""Every pixel its own tracer: where does its water rain out, all at once? Run in the root."""
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import wam2layers as wam


def timed(function, *args, **kwargs):
    seconds = []
    for _ in range(3):
        start = perf_counter()
        result = function(*args, **kwargs)
        seconds.append(perf_counter() - start)
    return result, min(seconds)


weather = wam.read("tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc")
rhine = wam.region("tests/test_data/region_rhine.nc", weather)
late = weather.time.dt.hour >= 12

# The tables don't depend on the tag: worked out once, and kept.
flow = wam.Flow(weather, keep=len(weather.time))
_, t_tables = timed(flow.prepare)
back, t_one = timed(flow.track, rain=rhine * late, total=True)
_, t_16 = timed(flow.track, rain=(rhine * late).expand_dims(copy=range(16)), total=True)

# Every pixel: an identity matrix. The rain of the afternoon only, so in two parts.
n = rhine.size
pixels = xr.DataArray(np.eye(n).reshape(*rhine.shape, n), dims=("latitude", "longitude", "pixel"),
                      coords={"latitude": weather.latitude, "longitude": weather.longitude})
start = perf_counter()
morning = flow.track(evaporation=pixels, stop=12, total=True)
table = flow.track(evaporation=pixels, air=morning.air, start=12, total=True).rain
t_all = perf_counter() - start

# Check 1: two routes to the same water. Forward from every pixel, or backward.
here = (back.evaporation * back.area).sum("time").transpose("latitude", "longitude").values.ravel()
from_pixels = (table * rhine * back.area).sum(["time", "latitude", "longitude"]).values
error = abs(from_pixels - here).sum() / here.sum()
assert error < 1e-9, f"forward and backward disagree: {error:.1e}"

# Check 2: check 1 can fail. Other mixing must give another answer.
other = wam.track(weather, rain=rhine * late, mixing=0, total=True)
changed = float(abs(other.evaporation - back.evaporation).sum() / back.evaporation.sum())
assert changed > 1e-3, "the comparison doesn't notice a change in the physics"

# Check 3: the matrix isn't wrong. Adding up every single movement, slowly, gives the same.
slow = sum(step.went["evaporation"][:n] for step in wam.film(flow, rhine * late * xr.ones_like(weather.rain), backward=True))
np.testing.assert_allclose(slow, here, rtol=1e-9, atol=1e-9 * here.max())

# Check 4: speed is a test too. Ratios, so that it also holds on a slower computer.
print(f"tables {t_tables:.3f} s, 1 region {t_one:.3f} s, 16 regions {t_16:.3f} s, {n} regions {t_all:.2f} s")
print(f"forward against backward: {error:.1e}; with other mixing: {changed:.1e}")
assert t_16 < 4 * t_one, f"16 regions cost {t_16 / t_one:.1f} times one region"
assert t_all < 400 * t_one, f"{n} regions cost {t_all / t_one:.0f} times one region"

plt.imshow(np.log10((table * back.area).sum("time").transpose("pixel", ...).values.reshape(n, n) + 1), cmap="Blues")
plt.gca().set(xlabel="rains out in pixel", ylabel="evaporates in pixel", title="log10 kg")
plt.savefig("every_pixel.png")
