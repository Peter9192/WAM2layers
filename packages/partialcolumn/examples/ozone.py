"""How much ozone is there above and below the tropopause, over the Andes?

The boundary between the troposphere and the stratosphere is not at the same height everywhere,
and neither is the ground. The profile is made up, such that we know the exact answer.
"""

import numpy as np

from partialcolumn import Points

levels = np.array([10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000.0])
x = np.linspace(-1, 1, 7)  # from the Pacific, over the mountains, to the Amazon
surface = 1010 - 430 * np.exp(-((x / 0.3) ** 2))  # [hPa]
tropopause = 130 + 40 * x  # [hPa]


def ozone(p):
    """Partial pressure over total pressure [ppb]: much in the stratosphere, little below."""
    return 40 + 8000 * np.exp(-p / 25)


def exact(a, b):
    """The integral of the function above."""
    return 40 * (b - a) - 8000 * 25 * (np.exp(-b / 25) - np.exp(-a / 25))


DOBSON = 0.000788  # from ppb hPa to Dobson units

columns = Points(levels, start=0, end=surface)
values = np.repeat(ozone(levels)[:, None], len(x), axis=1)
values[levels[:, None] > surface] = -999  # there is no air below the ground
ends = ozone(0), ozone(surface)

print("Ozone below the tropopause [Dobson units]")
print("surface [hPa]    tropopause    this package    sum of whole levels    exact")
part = columns.between(tropopause, surface)
ours = part.integral(values, *ends) * DOBSON
inside = (levels[:, None] > tropopause) & (levels[:, None] < surface)
simple = np.where(inside, values * np.gradient(levels)[:, None], 0).sum(axis=0) * DOBSON
truth = exact(tropopause, surface) * DOBSON
for row in zip(surface, tropopause, ours, simple, truth):
    print("{:13.0f} {:13.0f} {:15.1f} {:22.1f} {:8.1f}".format(*row))

above = columns.between(0, tropopause).integral(values, *ends)
whole = columns.between(0, surface).integral(values, *ends)
print(f"Both parts together are the whole column: {np.allclose(above + part.integral(values, *ends), whole)}")
