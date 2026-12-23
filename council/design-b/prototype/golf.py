"""Is the chance from backward tracking exactly the score of a shot forward?"""
from pathlib import Path
import numpy as np
from adjoint import backward
from follow import Weather, ledgers, shares
w = Weather(Path.home() / "wam2layers/council/base/tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc")
lat, lon = np.meshgrid(w.ds.latitude, w.ds.longitude, indexing="ij")
hole = ((lat >= 49) & (lat <= 51) & (lon >= 6) & (lon <= 8)).astype(float).reshape(-1, 1)
water = w.fields(0)[0].reshape(-1, 1)
back = backward(ledgers(w, 0, 23, backward=True), lambda i: hole, (41, 41))
chance = (back["air"] / water)[:, 0]
near = ((lat >= 48) & (lat <= 52) & (lon >= 5) & (lon <= 9)).reshape(-1)
best = np.argmax(np.where(np.tile(near, 2), 0, chance))
# forward: a tag in the air at the start
forward, air, rained = shares(ledgers(w, 0, 23), False, "spread"), np.zeros((3362, 1)), 0
ring = np.ones((2, 41, 41), bool); ring[:, 1:-1, 1:-1] = False
air[best] = 1.0
for _, s in forward:
    rained += float(((s.ground @ air) * hole).sum()); air = s.move @ air; air[ring.reshape(-1)] = 0
print(f"chance {chance[best]:.4%}, score {rained:.4%}, difference {rained / chance[best] - 1:.1e}")
