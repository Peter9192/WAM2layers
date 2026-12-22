"""The backend of the control centre: a simulation that can also go back in time.

This module knows nothing about the web. It wraps a Simulation, and adds what a person
at the controls needs: step back, reset, restart with other settings, and the fields
to look at.
"""

from collections import deque
from typing import get_args

import numpy as np

from wam2layers import forcing
from wam2layers.config import Config
from wam2layers.track.simulation import Simulation

# Settings that only change how the tracking is calculated. Changing them needs a
# restart (the timestep is fixed when a Simulation starts), but nothing else: the
# forcing data, the grid and the tagging region stay the same. The values say what
# the page should offer: a choice, or a number.
SAFE_SETTINGS = {
    "advection_scheme": list(
        get_args(Config.model_fields["advection_scheme"].annotation)
    ),
    "timestep": "number",
    "kvf": "number",
}


class Control:
    """A live Simulation with step back, reset and restart.

    Stepping back: the state never changes in place, so a snapshot of (time, state)
    is just a reference. But a state holds several fields of the whole grid (2.8 MB
    for the Eiffel case), and an experiment has thousands of steps. So a snapshot is
    kept only every `every` steps, and only the last `keep` of those. Going back to a
    step in between means going back to the snapshot before it and stepping forward
    again: the steps are deterministic, so that gives the same state, and it costs at
    most `every - 1` steps. Further back than the oldest snapshot, only reset helps.

    The start is always kept, so reset is just going back to it.

    Arguments:
        config: the settings of the experiment
        forcing_data: by default from the preprocessed data folder in the config
        every: keep a snapshot every this many steps
        memory: at most this many bytes of snapshots, by default 500 MB
    """

    def __init__(self, config: Config, forcing_data=None, every=10, memory=500e6):
        self.config, self.every, self.memory = config, every, memory
        self.forcing_data = forcing_data or forcing.from_config(config)
        self.restart()

    def restart(self, **settings):
        """Start again, optionally with other SAFE_SETTINGS."""
        if unknown := settings.keys() - SAFE_SETTINGS.keys():
            raise ValueError(f"These settings can't be changed here: {unknown}")
        # Validate again, so that e.g. an unknown advection scheme is refused
        config = Config.model_validate(self.config.model_dump() | settings)
        self.sim = Simulation(self.forcing_data, config)
        self.config = config
        self.start = self.sim.time, self.sim.state
        size = sum(field.nbytes for field in self.sim.state)
        self.snapshots = deque(maxlen=max(2, int(self.memory // size)))
        self.steps = 0
        self.snapshots.append((0, self.start))

    def step(self, n=1):
        """Take up to n steps, and stop at the end of the experiment."""
        for _ in range(n):
            if self.sim.finished:
                break
            self.sim.step()
            self.steps += 1
            if self.steps % self.every == 0:
                self.snapshots.append((self.steps, (self.sim.time, self.sim.state)))

    def back(self, n=1):
        """Go n steps back, or as far back as the snapshots go.

        Returns:
            whether it could go back all n steps
        """
        wanted = self.steps - n
        target = max(wanted, self.oldest)
        while self.snapshots[-1][0] > target:
            self.snapshots.pop()  # they are made again when stepping forward
        self.steps, (self.sim.time, self.sim.state) = self.snapshots[-1]
        self.step(target - self.steps)
        return target == wanted

    def reset(self):
        """Go back to the start, with the same settings."""
        self.sim.time, self.sim.state = self.start
        self.steps = 0
        self.snapshots.clear()
        self.snapshots.append((0, self.start))

    @property
    def oldest(self) -> int:
        """The earliest step that back() can return to."""
        return self.snapshots[0][0]

    def field(self, name: str, layer: str = "sum") -> np.ndarray:
        """Return a field at the current time, [M, N], for a layer or their sum.

        The tracked fields are totals since the start (the Simulation only starts new
        totals at output times, in run(); this class never calls that). The forcing
        fields are interpolated to the current time, as the tracking sees them.
        """
        sim, state = self.sim, self.sim.state
        if name not in FIELDS:
            raise ValueError(f"Unknown field {name}; choose from {list(FIELDS)}")
        if name in FORCING:
            [values] = sim.forcing.fields(sim.time, sim.grid, name)
            values = values * FORCING[name]
            if name == "fx":  # through the east side; per metre, as in the input
                values = values / sim.data.grid.dy
            elif name == "fy":  # through the south side
                values = values / sim.data.grid.dx
        elif name == "sources":
            values = state.tracked  # evaporation backward, precipitation forward
        else:
            values = getattr(state, name)
        if values.ndim == 3:
            values = values.sum(axis=0) if layer == "sum" else values[int(layer)]
        return np.asarray(values, dtype=np.float32)

    def fields(self) -> dict:
        """What field() can give, with a label and unit for each, for the page."""
        backward = self.config.tracking_direction == "backward"
        return {
            name: {
                "label": label if isinstance(label, str) else label[not backward],
                "unit": unit,
                "layered": layered,
            }
            for name, (label, unit, layered) in FIELDS.items()
        }

    def totals(self) -> dict:
        """The tracked water in the whole domain, in km3, to check that it adds up.

        What was tagged is still in the atmosphere, was found as a source, or left
        the domain (losses); gains were added to avoid negative values.
        """
        area = self.sim.data.grid.area
        s_track, tracked, tagged, losses, gains, _ = self.sim.state
        total = {
            "tagged": tagged,
            "in the atmosphere": s_track.sum(axis=0),
            "sources found": tracked.sum(axis=0),
            "losses": losses,
            "gains": gains,
        }
        return {k: float((v * area).sum()) / 1e12 for k, v in total.items()}

    def status(self) -> dict:
        """Where the simulation is, for the page."""
        return {
            "time": self.sim.time.strftime("%Y-%m-%d %H:%M"),
            "step": self.steps,
            "oldest": self.oldest,
            "snapshots": len(self.snapshots),
            "max_snapshots": self.snapshots.maxlen,
            "finished": self.sim.finished,
            "tagging": bool(np.any(self.sim.tagging_mask(self.sim.time))),
            "totals": self.totals(),
        }


# The forcing fields, and the factor to get them in the unit of FIELDS
FORCING = {"s": 1, "fx": 1, "fy": 1, "precip": 3600, "evap": 3600}

# What the page can show: a label, the unit, and whether it has layers. Some labels
# depend on the direction: (backward, forward).
FIELDS = {
    "s": ("moisture", "kg m-2", True),
    "fx": ("eastward moisture flux", "kg m-1 s-1", True),
    "fy": ("northward moisture flux", "kg m-1 s-1", True),
    "precip": ("precipitation", "mm h-1", False),
    "evap": ("evaporation", "mm h-1", False),
    "s_track": ("tracked moisture in the atmosphere", "kg m-2", True),
    "sources": (
        (
            "evaporation that ends up as tagged precipitation",
            "precipitation of tagged evaporation",
        ),
        "kg m-2",
        False,
    ),
    "tagged": (("tagged precipitation", "tagged evaporation"), "kg m-2", False),
    "losses": ("losses: left the domain", "kg m-2", False),
    "gains": ("gains: added against negative values", "kg m-2", False),
}
