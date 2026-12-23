"""Every pixel its own tracer: where does its water rain out, all at once? Run in the root of the repository."""
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import wam2layers as wam
from wam2layers.wings import fast  # wing: the two functions of a step in numba

DAY = "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"


def timed(function, *args, **kwargs):
    """Return the result and the fastest of five runs, in seconds."""
    seconds = []
    for _ in range(5):
        start = perf_counter()
        result = function(*args, **kwargs)
        seconds.append(perf_counter() - start)
    return result, min(seconds)


forcing = wam.open_forcing(DAY)
rhine = wam.region("tests/test_data/region_rhine.nc", forcing)
late = wam.during(forcing, "2022-08-31T12")

# All physics that doesn't depend on the tag, worked out once, and kept.
start = perf_counter()
flow = wam.Flow(forcing, mixing=3, keep=True)
back = flow.track(rain=rhine * late, engine=fast)
t_first = perf_counter() - start
back, t_one = timed(flow.track, rain=rhine * late, engine=fast)
_, t_16 = timed(flow.track, rain=(rhine * late).expand_dims(copy=range(16)), engine=fast)

# Every pixel: an identity matrix. Only the rain of the afternoon counts, so in two parts.
n = rhine.size
pixels = xr.DataArray(np.eye(n).reshape(*rhine.shape, n), dims=("latitude", "longitude", "pixel"),
                      coords={"latitude": forcing.latitude, "longitude": forcing.longitude, "pixel": range(n)})  # fmt: skip
noon = int((late == 0).sum()) - 1
morning, afternoon = (wam.Flow(forcing.isel(time=part), keep=True) for part in (slice(0, noon + 1), slice(noon, None)))
start = perf_counter()
air = morning.track(evaporation=pixels, engine=fast).in_air  # kg m-2, so it can start the next run
table = afternoon.track(evaporation=pixels, air=air, engine=fast).found
t_all = perf_counter() - start

# Check 1: two routes to the same water. Forward from every pixel, or backward.
here = (back.found * back.area).values.ravel()
from_pixels = (table * rhine * back.area).sum(["latitude", "longitude"]).values
error = abs(from_pixels - here).sum() / here.sum()
assert error < 1e-9, f"forward and backward disagree: {error:.1e}"

# Check 2: check 1 can fail. Other mixing must give another answer.
other = wam.track(forcing, rain=rhine * late, mixing=0)
changed = float(abs(other.found - back.found).sum() / back.found.sum())
assert changed > 1e-3, "the comparison doesn't notice a change in the physics"

# Check 3: fast isn't wrong. The readable step in numpy agrees.
slow = flow.track(rain=rhine * late)
np.testing.assert_allclose(back.found, slow.found, rtol=1e-9, atol=1e-9 * float(slow.found.max()))

# Check 4: speed is a test too. Ratios, so that it also holds on a slower computer.
print(f"first {t_first:.2f} s, 1 region {t_one:.3f} s, 16 regions {t_16:.3f} s, {n} regions {t_all:.2f} s")
print(f"forward against backward: {error:.1e}; with other mixing: {changed:.1e}")
assert t_16 < 4 * t_one, f"16 regions cost {t_16 / t_one:.1f} times one region"
assert t_all < 400 * t_one, f"{n} regions cost {t_all / t_one:.0f} times one region"

plt.imshow(np.log10((table * back.area).transpose("pixel", ...).values.reshape(n, n) + 1), cmap="Blues")
plt.gca().set(xlabel="rains out in pixel", ylabel="evaporates in pixel", title="log10 kg")
plt.savefig("every_pixel.png")
