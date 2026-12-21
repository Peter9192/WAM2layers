"""How the tracked moisture moves between grid cells: one module per scheme.

Each solver is called as solve(s, fx, fy, mass, dt) and returns the net inflow of s
into each grid cell:

    s: the tracked fraction of the moisture, [..., M, N]
    fx, fy: the fluxes through the east and the south side of each cell, in kg/s
    mass: the moisture in each cell at the start of the step, in kg
    dt: the timestep in seconds

A new scheme is a module with such a function, and a line in SOLVERS. The names are
those of the setting advection_scheme.
"""

from functools import partial

from wam2layers.model.solvers.limiters import LIMITERS, limited_advection
from wam2layers.model.solvers.mpdata import mpdata_advection
from wam2layers.model.solvers.upwind import horizontal_advection

SOLVERS = {
    "upwind": horizontal_advection,
    **{name: partial(limited_advection, limiter=name) for name in LIMITERS},
    "mpdata": mpdata_advection,
}
