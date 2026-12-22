"""The numerics of the model: numpy only, no files.

The objects (Grid, State, StepForcing) and the step, with everything a step uses:

    state = step(state, forcing, tagging, grid, dt, kvf, scheme)

model/step.py has the step, and the safeguards it needs.
"""

from wam2layers.model.grid import Grid, face_fluxes
from wam2layers.model.solvers import SOLVERS
from wam2layers.model.solvers.limiters import LIMITERS, limited_advection
from wam2layers.model.solvers.mpdata import mpdata_advection
from wam2layers.model.solvers.upwind import horizontal_advection
from wam2layers.model.state import State, StepForcing
from wam2layers.model.step import cap_outflow, courant_number, fit_in_column, step
from wam2layers.model.vertical import (
    calculate_fz,
    cap_vertical_flux,
    vertical_advection,
    vertical_convergence,
    vertical_dispersion,
)

__all__ = [
    "LIMITERS",
    "SOLVERS",
    "Grid",
    "State",
    "StepForcing",
    "calculate_fz",
    "cap_outflow",
    "cap_vertical_flux",
    "courant_number",
    "face_fluxes",
    "fit_in_column",
    "horizontal_advection",
    "limited_advection",
    "mpdata_advection",
    "step",
    "vertical_advection",
    "vertical_convergence",
    "vertical_dispersion",
]
