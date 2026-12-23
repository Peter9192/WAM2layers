"""Known answers: the paper case of the explainer, and the theory of the scientist and the purist."""
import numpy as np
from ledger import Air, make_ledger, make_shares

def run(air, dt, steps, start=None, tag=0.0):
    shape = air.water0.shape
    s = make_shares(make_ledger(air, dt, 3), backward=False)
    inside = np.zeros(shape, bool); inside[:, 1:-1, 1:-1] = True
    tagged = (np.zeros(shape) if start is None else start.astype(float)).reshape(-1, 1)
    last = 0
    for _ in range(steps):
        last = s.ground @ tagged
        tagged = s.move @ tagged + s.new @ np.full((shape[1] * shape[2], 1), tag)
        tagged[~inside.reshape(-1)] = 0
    return tagged.reshape(shape), last.reshape(shape[1:])

def flat(cells, water, wind, surface, layers=1):  # kg per cell; wind in kg/s; a ring around it
    shape = (layers, 3, cells + 2)
    east = np.full(shape, float(wind)); east[..., -1] = 0
    return Air(np.full(shape, float(water)), np.full(shape, float(water)), east, np.zeros(shape), *[np.full(shape[1:], float(surface))] * 2)

toy = flat(9, 8, 2, 0)
start = np.zeros((1, 3, 11)); start[0, 1, 3] = 8
print("paper: 4.5, 3, 0.5 ->", run(toy, 1, 2, start)[0][0, 1, 3:7])
e, dx = 4 / 86400, 100e3  # 1 m wide
air = flat(30, 25 * dx, 25 * 10, e * dx)
_, rain = run(air, 3600, 20 * 24, tag=1.0)
x = (np.arange(30) + 0.5) * dx
print("coast: largest difference from theory", abs(rain[1, 1:-1] / (e * dx * 3600) - (1 - np.exp(-e * x / 250))).max())
still = flat(1, 20, 0, 10 / 86400)
exact = 20 * (1 - np.exp(-23 * 3600 * 10 / 86400 / 20))
print("still air: ", run(still, 600, 138, tag=1.0)[0][0, 1, 1] / exact - 1)
