"""Every pixel its own tracer: where does its water rain out, all at once? Run in the root."""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import wam2layers as wam

DAY = "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"


def timed(function, *args, **kwargs):
    """Return the result and the fastest of five runs, in seconds."""
    seconds = []
    for _ in range(5):
        start = perf_counter()
        result = function(*args, **kwargs)
        seconds.append(perf_counter() - start)
    return result, min(seconds)


# All physics that doesn't depend on the tag, worked out once: numbers per cell and step
air = wam.open_air(DAY)
flow, t_flow = timed(wam.prepare, air, longest_step="10min", mixing=3)

# A tag is an array with latitude and longitude. Time and any other dimension are optional:
# each value of another dimension is one more tracer
rhine = xr.open_dataarray("tests/test_data/region_rhine.nc").reset_coords(drop=True).fillna(0)
event = rhine * (air.time.dt.hour >= 12)
columns = rhine.size
pixels = rhine.copy(data=np.zeros(rhine.shape)).expand_dims(pixel=columns).copy()
pixels.values[:] = np.eye(columns).reshape(columns, *rhine.shape)
sixteen = event.expand_dims(copy=16)

back, t_one = timed(flow.backward, rain=event)
_, t_16 = timed(flow.backward, rain=sixteen)
table, t_all = timed(flow.forward, evaporation=pixels, within=event > 0)  # `within`: rain that counts

# Check 1: two different routes to the same water. Forward from every pixel, or backward
from_pixels = (table.rain * rhine * air.area).sum(["latitude", "longitude"]).values
here = (back.evaporation * air.area).values.ravel()
error = np.abs(from_pixels - here).sum() / from_pixels.sum()
assert error < 1e-9, f"forward and backward disagree: {error:.1e}"

# Check 2: check 1 can fail. Other mixing between the layers must give another answer
other = wam.prepare(air, longest_step="10min", mixing=0).backward(rain=event)
changed = np.abs(from_pixels - (other.evaporation * air.area).values.ravel()).sum() / from_pixels.sum()
assert changed > 100 * error, "the comparison doesn't notice a change in the physics"

# Check 3: fast isn't wrong. Follow the Rhine once more, with a plain loop over the moves of
# each ledger. `chance`: how likely is it that water in this cell becomes the rain we tagged?
chance, found = np.zeros(flow.shape), np.zeros(rhine.shape)
for ledger in reversed(flow.ledgers):
    found += (ledger.evaporation * chance).sum(axis=0)
    kg = sum(kg * wam.at_goal(chance, name) for name, kg in ledger.moves.items())
    kg = kg + ledger.rain * event.sel(time=ledger.time).values
    water = ledger.before - ledger.vanished
    chance = np.divide(kg, water, out=np.zeros(flow.shape), where=water > 0) * flow.inside
np.testing.assert_allclose(here, found.ravel(), rtol=1e-9, atol=1e-9 * found.max())

# Check 4: speed is a test too. Ratios, so that it also holds on a slower computer
assert t_16 < 4 * t_one, f"16 regions cost {t_16 / t_one:.1f} times one region"
assert t_all < 400 * t_one, f"1681 regions cost {t_all / t_one:.0f} times one region"

print(f"prepare {t_flow:.3f} s, 1 region {t_one:.3f} s, 1681 regions {t_all:.2f} s")
print(f"forward against backward: {error:.1e}; with other mixing: {changed:.1e}")
plt.imshow(np.log10((table.rain * air.area).values.reshape(columns, -1) + 1), cmap="Blues")
plt.gca().set(xlabel="rains out in pixel", ylabel="evaporates in pixel", title="log10 kg")
plt.savefig("every_pixel.png")
