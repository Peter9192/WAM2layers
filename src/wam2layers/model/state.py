"""The state of a simulation, and the atmosphere during one timestep.

NamedTuples of numpy arrays, so that JAX takes them as they are.
"""

from typing import NamedTuple

import numpy as np


class State(NamedTuple):
    """The tracked moisture now, and what happened to it since the last output.

    The first dimension of the 3D fields is the layer, from the bottom up.
    """

    s_track: np.ndarray  # tracked moisture in the atmosphere, kg/m2, [L, M, N]
    tracked: np.ndarray  # tracked moisture that left the atmosphere, kg/m2, [L, M, N]
    tagged: np.ndarray  # newly tagged moisture, kg/m2, [M, N]
    losses: np.ndarray  # crossed the boundary or didn't fit in the column, [M, N]
    gains: np.ndarray  # added to prevent negative values, kg/m2, [M, N]
    correction: np.ndarray  # strongest reduction of the fluxes, 1 is none, [L, M, N]

    @classmethod
    def start(cls, s_track):
        """Start with this tracked moisture, and nothing else."""
        zeros = 0 * s_track
        return cls(s_track, zeros, zeros[0], zeros[0], zeros[0], zeros + 1)


class StepForcing(NamedTuple):
    """The atmosphere during one timestep, from the preprocessed data.

    The states are always in the order of time, also when tracking backward. The other
    fields are at the middle of the timestep.
    """

    s0: np.ndarray  # total moisture at the earliest time, kg/m2, [L, M, N]
    s1: np.ndarray  # total moisture at the latest time, kg/m2, [L, M, N]
    fx: np.ndarray  # eastward flux through the east side of each cell, kg/s, [L, M, N]
    fy: np.ndarray  # northward flux through the south side, kg/s, [L, M, N]
    precip: np.ndarray  # rain, kg/m2/s, [M, N]
    evap: np.ndarray  # evaporation, kg/m2/s, [M, N]
