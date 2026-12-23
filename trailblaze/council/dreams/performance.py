"""Every pixel its own tracer: where does its water rain out, all at once? Run in the root."""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

import wam2layers as wam

DAY = "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
ALL_DAY = ("2022-08-31T00:00", "2022-08-31T23:00")
EVENT = ("2022-08-31T12:00", "2022-08-31T23:00")


def timed(function, *args, **kwargs):
    """Return the result and the fastest of five runs, in seconds."""
    seconds = []
    for _ in range(5):
        start = perf_counter()
        result = function(*args, **kwargs)
        seconds.append(perf_counter() - start)
    return result, min(seconds)


# All physics that doesn't depend on the tag, worked out once: numbers per cell and step
forcing = wam.open_forcing(DAY)
flow, t_flow = timed(wam.prepare, forcing, timestep=600, kvf=3)

# A tag is an array [tracer, latitude, longitude]; one tracer or thousands, same function
rhine = wam.open_region("tests/test_data/region_rhine.nc").values[np.newaxis]
pixels = np.eye(rhine.size, dtype="float32").reshape(-1, *rhine.shape[1:])
when = {"evaporation": ALL_DAY, "rain": EVENT}

back, t_one = timed(flow.backward, rhine, **when)
_, t_16 = timed(flow.backward, np.repeat(rhine, 16, axis=0), **when)
table, t_all = timed(flow.forward, pixels, **when)  # kg that evaporates here, rains there

# Check 1: two different routes to the same water. Forward from every pixel, or backward
from_pixels = (table.rain * rhine).sum(axis=(1, 2))
error = np.abs(from_pixels - back.evaporation[0].ravel()).sum() / from_pixels.sum()
assert error < 1e-4, f"forward and backward disagree: {error:.1e}"

# Check 2: check 1 can fail. Other mixing between the layers must give another answer
other = wam.prepare(forcing, timestep=600, kvf=0).backward(rhine, **when)
changed = np.abs(from_pixels - other.evaporation[0].ravel()).sum() / from_pixels.sum()
assert changed > 100 * error, "the comparison doesn't notice a change in the physics"

# Check 3: fast isn't wrong. The slow, readable version of the same step agrees
slow = flow.backward(rhine, engine="numpy", **when)
np.testing.assert_allclose(back.evaporation, slow.evaporation, rtol=1e-4, atol=1)

# Check 4: speed is a test too. Ratios, so that it also holds on a slower computer
assert t_16 < 4 * t_one, f"16 regions cost {t_16 / t_one:.1f} times one region"
assert t_all < 400 * t_one, f"1681 regions cost {t_all / t_one:.0f} times one region"

print(f"prepare {t_flow:.3f} s, 1 region {t_one:.3f} s, 1681 regions {t_all:.2f} s")
print(f"forward against backward: {error:.1e}; with other mixing: {changed:.1e}")
plt.imshow(np.log10(table.rain.reshape(rhine.size, -1) + 1), cmap="Blues")
plt.gca().set(xlabel="rains out in pixel", ylabel="evaporates in pixel", title="log10 kg")
plt.savefig("every_pixel.png")
