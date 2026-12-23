"""Every pixel its own tracer: where does its water rain out, all at once? Run in the root."""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

import wam2layers as wam

DAY = "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
EVENT = slice("2022-08-31T12:00", "2022-08-31T23:00")


def timed(function, *args, **kwargs):
    """Return the result and the fastest of five runs, in seconds."""
    seconds = []
    for _ in range(5):
        start = perf_counter()
        result = function(*args, **kwargs)
        seconds.append(perf_counter() - start)
    return result, min(seconds)


# All physics that doesn't depend on the tag, worked out once: numbers per cell and step
weather = wam.open_weather(DAY, wam.recipes.version3)
def prepare(kvf):
    return wam.link(weather, wam.Layers(2, mixing=wam.kvf(kvf)), timestep="10min", engine="fast").load()
flow, t_flow = timed(prepare, 3)

# A tag is an array [tracer, latitude, longitude]; one tracer or thousands, same function
rhine = wam.region("tests/test_data/region_rhine.nc", weather).values[np.newaxis]
pixels = np.eye(rhine.size, dtype="float32").reshape(-1, *rhine.shape[1:])

back, t_one = timed(flow.follow, wam.rain(rhine, EVENT))
_, t_16 = timed(flow.follow, wam.rain(np.repeat(rhine, 16, axis=0), EVENT))
table, t_all = timed(flow.follow, wam.evaporation(pixels), count=EVENT)  # kg that evaporates here, rains there

def kg(run):
    return (run.found.isel(tag=0) * weather.area).values.ravel()


# Check 1: two different routes to the same water. Forward from every pixel, or backward
from_pixels = (table.found.values * weather.area.values * rhine).sum(axis=(1, 2))
error = np.abs(from_pixels - kg(back)).sum() / from_pixels.sum()
assert error < 1e-4, f"forward and backward disagree: {error:.1e}"

# Check 2: check 1 can fail. Other mixing between the layers must give another answer
other = prepare(kvf=0).follow(wam.rain(rhine, EVENT))
changed = np.abs(from_pixels - kg(other)).sum() / from_pixels.sum()
assert changed > 100 * error, "the comparison doesn't notice a change in the physics"

# Check 3: fast isn't wrong. The slow, readable version of the same step agrees
slow = flow.follow(wam.rain(rhine, EVENT), engine="numpy")
np.testing.assert_allclose(kg(back), kg(slow), rtol=1e-4, atol=1)

# Check 4: speed is a test too. Ratios, so that it also holds on a slower computer
assert t_16 < 4 * t_one, f"16 regions cost {t_16 / t_one:.1f} times one region"
assert t_all < 400 * t_one, f"1681 regions cost {t_all / t_one:.0f} times one region"

print(f"prepare {t_flow:.3f} s, 1 region {t_one:.3f} s, 1681 regions {t_all:.2f} s")
print(f"forward against backward: {error:.1e}; with other mixing: {changed:.1e}")
plt.imshow(np.log10(table.found.values.reshape(rhine.size, -1) + 1), cmap="Blues")
plt.gca().set(xlabel="rains out in pixel", ylabel="evaporates in pixel", title="log10 kg")
plt.savefig("every_pixel.png")
