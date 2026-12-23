"""Another rule for unexplained water, one that can't be negative: fetch it from the neighbours.

The core lets water that vanishes leave its tag behind, so more than 100% can be found. Here, water
that is missing in one column and too much in the next first moves between them: the smallest
movements that do so, over at most about `reach`. Only what is left has no reason. Water that then
vanishes takes its tag along, to the edge of the books: forward it counts as `edge`.

    flow = Repaired(forcing, reach=300e3)    # 300 km is a guess
    flow.track(rain=tag)                     # everything else as in the core

    python -m wam2layers.wings.repair        # both rules next to each other, where the truth is known

For small areas only: it keeps a table of all columns against all columns.
"""

import warnings
from dataclasses import replace

import numpy as np

import wam2layers as wam

SOUTH, EAST = 1, 2


class Repaired(wam.Flow):
    def __init__(self, forcing, mixing=3, longest_step=600, keep=False, reach=300e3):
        super().__init__(forcing, mixing, longest_step, keep)
        self.settings["reach"] = reach
        rows, columns = self.forcing.rain.shape[1:]
        if self.wraps or rows * columns > 5000:
            raise ValueError("The repair is only made for small areas")
        # Water flows from a high column to a low one, as heat does: more easily through a long
        # side and over a short distance. How high must each column be to send what it has too much?
        east = np.repeat(self._east_side**2 / self.area, columns, 1)
        south = np.repeat(self._south_side[1:] / self._east_side, columns, 1)
        east[:, -1] = south[-1] = 0  # nothing through the outer sides
        self._ease = {SOUTH: south, EAST: east}
        number = np.arange(rows * columns).reshape(rows, columns)
        flows = np.zeros((number.size, number.size))
        for axis, ease in self._ease.items():
            a, b = number.ravel(), np.roll(number, -1, axis - 1).ravel()
            for i, j in (a, b), (b, a):
                np.add.at(flows, (i, i), ease.ravel())
                np.add.at(flows, (i, j), -ease.ravel())
        self._height = np.linalg.inv(flows + np.diag((self.area + 0 * east).ravel() / reach**2))

    def moves(self, i):
        kept = i in self._kept
        steps = super().moves(i)
        if not kept:
            steps[:] = [self.repair(m) for m in steps]
        return steps

    def repair(self, m):
        missing = m.appeared - m.vanished
        height = -(self._height @ missing.sum(0).ravel()).reshape(missing.shape[1:])
        part = (m.before + m.after) / (m.before + m.after).sum(0)
        flows = {}
        for axis, ease in self._ease.items():
            kg = ease * (height - np.roll(height, -1, axis - 1))
            flows[axis] = kg * (part + np.roll(part, -1, axis)) / 2
        # Not more than the water that would have stayed: then no part gets above 1
        stays = np.minimum(m.before - m.vanished, m.after - m.appeared)
        for axis, on, back in m.between.values():
            stays = stays - np.maximum(on + np.roll(back, 1, axis), back + np.roll(on, 1, axis))
        stays = np.maximum(stays - np.maximum(m.rain + m.edge_out, m.evaporation + m.edge_in), 0)
        busy = sum(abs(x) + abs(np.roll(x, 1, axis)) for axis, x in flows.items())
        free = np.minimum(1, stays / np.maximum(busy, 1e-300))
        between = dict(m.between)
        for axis, x in flows.items():
            x = x * np.minimum(free, np.roll(free, -1, axis))
            missing = missing + x - np.roll(x, 1, axis)
            between[f"repair {axis}"] = (axis, np.maximum(x, 0), np.maximum(-x, 0))
        gone = np.maximum(-missing, 0)
        return replace(
            m, between=between, appeared=np.maximum(missing, 0), vanished=0 * gone,
            edge_out=m.edge_out + gone,
        )  # fmt: skip


def weather(days=4, noise=0.0, wind=2.0, rain=1.0, evaporation=1.0, seed=1):
    """Steady weather with 8 mm a day of rain and evaporation; then the data get something wrong."""
    draw, grid = (
        np.random.default_rng(seed),
        dict(hours=24 * days, latitude=np.arange(55, 49.9, -0.25)),
    )
    grid["longitude"] = np.arange(0, 5.1, 0.25)
    size, layer = (24 * days + 1, 1, 21, 21), np.array([12.0, 8])[:, None, None]
    flat = 8 / 86400
    forcing = wam.made_up(
        water=layer * np.ones(size),
        east=wind,
        rain=flat * rain,
        evaporation=flat * evaporation,
        **grid,
    )
    return forcing.assign(water=forcing.water * (1 + noise * draw.normal(size=size)))


def compare(right, wrong, reach):
    """Follow rain on the last day: with the right data, and with the wrong ones by each rule."""
    tag = wam.region([2.5, 51, 4, 54], right) * wam.during(right, right.time.values[-25])
    flows = {"truth": wam.Flow(right), "net": wam.Flow(wrong)}
    flows |= {f"repair {r / 1e3:.0f} km": Repaired(wrong, reach=r) for r in reach}
    result = {}
    for name, flow in flows.items():
        output = flow.track(rain=tag)
        kg = wam.budget(output)
        parts = [100 * float(kg[x] / kg.tagged) for x in ("found", "edge", "in_air", "unexplained")]
        truth = output if name == "truth" else truth  # noqa: F821
        result[name] = [*parts, 100 * wam.misplaced(truth, output)]
    return result


CASES = {
    "every hour 2% noise in the water": (weather(), weather(noise=0.02)),
    "half of the rain missing": (weather(10, wind=0.5), weather(10, wind=0.5, rain=0.5)),
    "half of the evaporation missing": (weather(), weather(evaporation=0.5)),
    "the wind reversed": (weather(), weather(wind=-2.0)),
}


def main():
    warnings.simplefilter("ignore")
    print(
        f"{'% of the tagged rain':28}{'found':>8}{'edge':>8}{'in air':>8}{'no reason':>11}{'misplaced':>11}"
    )
    for case, (right, wrong) in CASES.items():
        print(case)
        for name, (*parts, elsewhere) in compare(right, wrong, (300e3, 1e8)).items():
            found, edge, air, no_reason = parts
            print(f"  {name:26}{found:8.1f}{edge:8.1f}{air:8.1f}{no_reason:11.1f}{elsewhere:11.1f}")


if __name__ == "__main__":
    main()
