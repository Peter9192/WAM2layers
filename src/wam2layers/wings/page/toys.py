"""Small made-up weather for the page. All numbers come from the core of the package."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ... import moves as core
from ...flow import Flow
from ...forcing import made_up


def row_of_cells(parts=(0.25, 0.5, 1.0), hours=8, cells=16):
    """A steady wind that carries a part of each cell to the next one, every hour.

    Returns for each part the tagged water in every cell after each hour, in kg m-2.
    """
    result = {}
    for part in parts:
        flow = Flow(made_up(1, longitude=np.arange(float(cells)), water=8), longest_step=3600)
        metres = flow.area[0, 0] / flow._east_side[0, 0]
        # A hair less than 1, so that rounding can't ask for more water than there is
        wind = min(part, 1 - 1e-12) * metres / 3600
        air = made_up(hours, longitude=np.arange(float(cells)), water=8, east=wind)
        tagged = air.water.isel(time=0) * (air.longitude == 2)
        states = [tagged.values.ravel()]
        for hour in range(hours):
            one = Flow(air.isel(time=slice(hour, hour + 2)), longest_step=3600)
            tagged = one.track(air=tagged).in_air
            states.append(tagged.values.ravel())
        result[f"{part:g}"] = np.array(states)
    return result


class TagLeaves(Flow):
    """The other rule: water that vanishes takes its part of the tag along."""

    def moves(self, i):
        steps = super().moves(i)
        return [
            replace(m, edge_out=m.edge_out + m.vanished, vanished=0 * m.vanished) for m in steps
        ]


VANISHING = {  # water in one closed cell, hour by hour; and how much tag is really left
    "noise": ([10, 7, 10, 7, 10, 7, 10], lambda water: 0 * water + 4),
    "leak": ([10, 8.5, 7, 5.5, 4, 2.5, 1], lambda water: 0.4 * water),
}


def vanishing():
    """A closed cell with 10 kg m-2, of which 4 are tagged. The data say that water vanishes.

    noise: an error in the data that comes and goes; nothing really left.
    leak: water really leaves, together with its tag, but the data don't say how.
    """
    result = {}
    for name, (water, truth) in VANISHING.items():
        water = np.array(water, float)
        air = made_up(len(water) - 1, longitude=[0.0, 1.0], water=water[:, None, None, None])
        rows = {"water": water, "truth": truth(water)}
        for rule, kind in (("stays", Flow), ("leaves", TagLeaves)):
            tagged = 0.4 * air.water.isel(time=0)
            states = [tagged.values.ravel()[0]]
            for hour in range(len(water) - 1):
                one = kind(air.isel(time=slice(hour, hour + 2)), longest_step=3600)
                tagged = quietly(one.track, air=tagged).in_air
                states.append(tagged.values.ravel()[0])
            rows[rule] = np.array(states)
        result[name] = rows
    return result


def backward_in_version_3(moves, chance, tag, books):
    """Water that appears without a reason counts as water that was there already."""
    was_there = moves.after - moves.appeared
    chance = core.ratio(chance * moves.after[..., None], was_there[..., None])
    cells, ground, edge = core.carry(moves.reverse, chance, tag)
    books["found"] += ground
    books["edge"] += edge
    books["tagged"] += moves.rain.sum(0)[..., None] * tag
    return core.ratio(cells, moves.before[..., None])


def both_ways():
    """One closed cell. Hour 1: 1 kg evaporates. Hour 2: 10 kg appear. Hour 3: 4 kg rain.

    How much of the evaporation of hour 1 is in the rain of hour 3? In kg m-2: going
    forward, and going backward with the rule of version 3 and with ours.
    """
    hour = np.arange(4)[:, None, None]
    air = made_up(
        3, longitude=[0.0, 1.0], water=np.array([9.0, 10, 20, 16])[:, None, None, None],
        evaporation=(hour == 1) / 3600, rain=4 * (hour == 3) / 3600,
    )  # fmt: skip
    flow = Flow(air, longest_step=3600)
    old = SimpleNamespace(
        backward=backward_in_version_3, forward=core.forward, __name__="version 3"
    )
    # Only the first cell counts; the other one is a copy
    forward = quietly(flow.track, evaporation=1).found
    backward = quietly(flow.track, rain=1)
    version_3 = quietly(flow.track, rain=1, engine=old)
    first = {
        "forward": forward, "backward": backward.found, "appeared": backward.appeared,
        "version 3": version_3.found,
    }  # fmt: skip
    return {name: float(x.values.ravel()[0]) for name, x in first.items()}


def quietly(function, *args, **options):
    """Without the warning that much water is unexplained: that is the point here."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return function(*args, **options)
