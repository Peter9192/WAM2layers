"""Do threads help? Each thread follows its own block of tracers."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
from follow import Weather, follow, ledgers, shares
w = Weather(Path.home() / "wam2layers/council/base/tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc")
steps = shares(ledgers(w, 0, 23), False)
pixels = np.eye(41 * 41)
for threads in (1, 2, 4, 8):
    t = perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        r = list(pool.map(lambda a: follow(steps, lambda i: pixels[:, a:a + 64], 64, shape=(41, 41))["ground"], range(0, 1681, 64)))
    print(threads, "threads:", round(perf_counter() - t, 2), "s", flush=True)
