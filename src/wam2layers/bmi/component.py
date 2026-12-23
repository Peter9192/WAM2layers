"""The parts of the Basic Model Interface that are the same for all our components."""

from datetime import timedelta
from typing import NamedTuple

import numpy as np
import yaml
from bmipy import Bmi

from wam2layers.bmi.variables import Variable
from wam2layers.utils.calendar import CfDateTime, cftime_from_iso

LATLON_GRID = 0
SCALAR_GRID = 1


class Component(Bmi):
    """A BMI component on a latitude-longitude grid.

    A subclass lists its variables and has two methods:

    - `setup(**settings)` gets what is in the configuration file, and calls `allocate`.
    - `step()` advances the model by one time step.

    The arrays are in `self.values`, by short name, with shape (latitude, longitude).

    BMI time always starts at 0 and increases. Also when we track backward: then it is the
    time that we have gone back. `self.sign` is the direction in which the calendar moves.
    """

    name: str
    inputs: dict[str, Variable] = {}
    outputs: dict[str, Variable] = {}

    timestep: float
    end_time: float

    def setup(self, **settings) -> None:
        raise NotImplementedError

    def step(self) -> None:
        raise NotImplementedError

    def allocate(self, x, y) -> None:
        """Make the arrays. `x` is longitude and `y` is latitude (decreasing)."""
        self.x = np.asarray(x, dtype="float64")
        self.y = np.asarray(y, dtype="float64")
        self.values = {
            key: np.zeros(1 if var.is_scalar else (len(self.y), len(self.x)))
            for key, var in {**self.inputs, **self.outputs}.items()
        }

    # Control
    def initialize(self, config_file: str) -> None:
        with open(config_file) as f:
            settings = yaml.safe_load(f)
        self.time = 0.0
        everything = {**self.inputs, **self.outputs}
        self._key = {var.name: key for key, var in everything.items()}
        self._variable = {var.name: var for var in everything.values()}
        self.setup(**settings)

    def update(self) -> None:
        self.step()
        self.time += self.get_time_step()

    def update_until(self, time: float) -> None:
        while self.time < time and self.time + self.get_time_step() <= time + 1e-6:
            self.update()

    def finalize(self) -> None:
        pass

    # Time
    def get_start_time(self) -> float:
        return 0.0

    def get_end_time(self) -> float:
        return float(self.end_time)

    def get_current_time(self) -> float:
        return float(self.time)

    def get_time_step(self) -> float:
        return float(self.timestep)

    def get_time_units(self) -> str:
        return "s"

    # Information about variables
    def get_component_name(self) -> str:
        return self.name

    def get_input_item_count(self) -> int:
        return len(self.inputs)

    def get_output_item_count(self) -> int:
        return len(self.outputs)

    def get_input_var_names(self) -> tuple[str, ...]:
        return tuple(var.name for var in self.inputs.values())

    def get_output_var_names(self) -> tuple[str, ...]:
        return tuple(var.name for var in self.outputs.values())

    def get_var_grid(self, name: str) -> int:
        return SCALAR_GRID if self._variable[name].is_scalar else LATLON_GRID

    def get_var_type(self, name: str) -> str:
        # The one name that numpy, remotebmi and xmipy all understand
        return "double"

    def get_var_units(self, name: str) -> str:
        return self._variable[name].units

    def get_var_itemsize(self, name: str) -> int:
        return self._array(name).itemsize

    def get_var_nbytes(self, name: str) -> int:
        return self._array(name).nbytes

    def get_var_location(self, name: str) -> str:
        return "node"

    # Getting and setting values. Outside the component, arrays are always flat.
    def _array(self, name: str) -> np.ndarray:
        return self.values[self._key[name]]

    def get_value_ptr(self, name: str) -> np.ndarray:
        return self._array(name).reshape(-1)  # a view, not a copy

    def get_value(self, name: str, dest: np.ndarray) -> np.ndarray:
        dest[:] = self.get_value_ptr(name)
        return dest

    def get_value_at_indices(
        self, name: str, dest: np.ndarray, inds: np.ndarray
    ) -> np.ndarray:
        dest[:] = self.get_value_ptr(name)[inds]
        return dest

    def set_value(self, name: str, src: np.ndarray) -> None:
        self.get_value_ptr(name)[:] = np.ravel(src)

    def set_value_at_indices(
        self, name: str, inds: np.ndarray, src: np.ndarray
    ) -> None:
        self.get_value_ptr(name)[inds] = src

    # Grid
    def get_grid_rank(self, grid: int) -> int:
        return 2 if grid == LATLON_GRID else 0

    def get_grid_size(self, grid: int) -> int:
        return len(self.y) * len(self.x) if grid == LATLON_GRID else 1

    def get_grid_type(self, grid: int) -> str:
        # Not "uniform_rectilinear": its spacing should be positive, and our latitude
        # decreases.
        return "rectilinear" if grid == LATLON_GRID else "scalar"

    def get_grid_shape(self, grid: int, shape: np.ndarray) -> np.ndarray:
        shape[:] = (len(self.y), len(self.x))
        return shape

    def get_grid_x(self, grid: int, x: np.ndarray) -> np.ndarray:
        x[:] = self.x
        return x

    def get_grid_y(self, grid: int, y: np.ndarray) -> np.ndarray:
        y[:] = self.y
        return y

    def get_grid_node_count(self, grid: int) -> int:
        return self.get_grid_size(grid)

    # Everything below is for other types of grids
    def _other_grid(self, *args):
        raise NotImplementedError(f"{self.name} has a rectilinear grid")

    get_grid_spacing = _other_grid
    get_grid_origin = _other_grid
    get_grid_z = _other_grid
    get_grid_edge_count = _other_grid
    get_grid_face_count = _other_grid
    get_grid_edge_nodes = _other_grid
    get_grid_face_edges = _other_grid
    get_grid_face_nodes = _other_grid
    get_grid_nodes_per_face = _other_grid


class Clock(NamedTuple):
    """Translates BMI time (seconds since the start) to the calendar, and back."""

    start: CfDateTime
    sign: int

    @classmethod
    def from_settings(cls, start_date, end_date, direction, calendar):
        first = start_date if direction == "forward" else end_date
        return cls(
            cftime_from_iso(first, calendar), 1 if direction == "forward" else -1
        )

    def date(self, time: float):
        return self.start + self.sign * timedelta(seconds=time)


def duration(start_date, end_date, calendar, timestep) -> float:
    """Return the length of a run in seconds, in whole time steps."""
    length = cftime_from_iso(end_date, calendar) - cftime_from_iso(start_date, calendar)
    return length.total_seconds() // timestep * timestep
