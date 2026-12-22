"""Three rivers flow into a lake. From which one is the drinking water that we take out?"""

from dataclasses import replace

import numpy as np

from wherefrom import Flows, courant_number, infer_exchange, trace

DAY, NY, NX = 86400.0, 20, 30
RIVERS = {"clean river": (2, 0, 30.0), "farm river": (9, 0, 20.0), "city river": (17, 0, 10.0)}
INTAKE = 5, NX - 1  # row and column

# The wind drives a gyre in the shallow layer (0). It also pushes water to the east, that flows
# back through the deep layer (1). All in m3/s.
rows, columns = np.meshgrid(np.linspace(0, np.pi, NY + 1), np.linspace(0, np.pi, NX + 1), indexing="ij")
stream = 60 * np.sin(rows) * np.sin(columns)
to_the_east = 15 * np.sin(np.linspace(0, np.pi, NX + 1))
x = np.stack([np.diff(stream, axis=0) + to_the_east, np.tile(-to_the_east, (NY, 1))])
y = np.stack([-np.diff(stream, axis=1), np.zeros((NY + 1, NX))])

# On top of that, the water of each river goes to the intake through the shallow layer
entering, leaving = np.zeros((2, 2, NY, NX))
for row, column, discharge in RIVERS.values():
    entering[0, row, column] = discharge
    x[0, row, 1:NX] += discharge
    first, last = sorted((row, INTAKE[0]))
    y[0, first + 1 : last + 1, NX - 1] += discharge * np.sign(INTAKE[0] - row)
leaving[0, *INTAKE] = sum(discharge for *_, discharge in RIVERS.values())

volume = np.full((2, NY, NX), 5e6)  # [m3], and it stays like that
days, dt = 365, DAY / 2
flows = Flows(x, y, None, entering, leaving)
flows = replace(flows, z=infer_exchange(volume, volume, flows, dt))  # so this must go up or down
stocks, all_flows = [volume] * (2 * days + 1), [flows] * (2 * days)
print(f"At most {courant_number(volume, flows, dt).max():.0%} of the water in a cell leaves in a step.")

at_intake = np.zeros((NY, NX))
at_intake[INTAKE] = 1

print("\nWater at the intake in the first year [million m3]")
backward = sum(s.left for s in trace(stocks, all_flows, dt, tag=at_intake, backward=True))
for name, (row, column, _) in RIVERS.items():
    river = np.zeros((NY, NX))
    river[row, column] = 1
    forward = sum(s.left for s in trace(stocks, all_flows, dt, tag=river))
    print(
        f"  {name:12} followed forward: {forward.sum() / 1e6:7.3f}   "
        f"traced back from the intake: {backward[:, row, column].sum() / 1e6:7.3f}"
    )
total = leaving.sum() * dt * len(all_flows)
print(f"  The other {total / 1e6 - backward.sum() / 1e6:.0f} of {total / 1e6:.0f} was in the lake already.")
print("One run backward gives the answer for all rivers at once.")
