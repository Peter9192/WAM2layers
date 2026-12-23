"""Runs any set of BMI components together.

This module knows nothing about moisture, and it uses nothing but BMI. A composition
looks like this (see `compose.py`, or `wam2layers compose <config file>`):

    components:
      forcing:
        class: wam2layers.bmi.forcing:Forcing
        config: {...}             # is written to a file for BMI's `initialize`
      tracker:
        class: wam2layers.bmi.tracker:Tracker
        grid_from: forcing        # adds x and y, the coordinates of that component
        config: {...}
    links:                        # only needed if names or units differ
      - {from: land.evaporation, to: tracker.evap, factor: 1000}

A class can be `module:Class` for a component in Python, `library.so` for a compiled one,
and `grpc://localhost:50051` or `http://localhost:50051` for one that runs elsewhere.
"""

import importlib
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import xarray as xr
import yaml
from bmipy import Bmi

logger = logging.getLogger(__name__)

EPSILON = 1e-6  # seconds


def create(where: str) -> Bmi:
    """Make a component, or a connection to it."""
    if where.startswith("grpc://"):
        import grpc
        from grpc4bmi.bmi_grpc_client import BmiClient

        return BmiClient(grpc.insecure_channel(where.removeprefix("grpc://")))
    if where.startswith("http://"):
        from remotebmi import RemoteBmiClient

        return RemoteBmiClient(where, max_keepalive_connections=1)
    if where.endswith((".so", ".dll", ".dylib")):
        from xmipy import XmiWrapper

        return XmiWrapper(Path(where).absolute())
    module, name = where.split(":")
    return getattr(importlib.import_module(module), name)()


class Link:
    """Copies one variable from one component to another."""

    def __init__(self, source: Bmi, source_name, target: Bmi, target_name, factor=None):
        self.source, self.source_name = source, source_name
        self.target, self.target_name = target, target_name
        self.factor = factor
        label = f"{source_name} -> {target_name}"

        size = _size(source, source_name)
        if size != _size(target, target_name):
            raise ValueError(f"{label}: the grids have a different size")
        units = _units(source, source_name), _units(target, target_name)
        if factor is None and None not in units and units[0] != units[1]:
            raise ValueError(f"{label}: units differ {units}, please give a factor")

        self.buffer = np.empty(size, dtype=source.get_var_type(source_name))
        self.pointer: Optional[np.ndarray] = None
        try:  # saves a copy
            self.pointer = np.ravel(source.get_value_ptr(source_name))  # still a view
        except NotImplementedError:
            pass

    def transfer(self):
        values = self.pointer
        if values is None:
            self.source.get_value(self.source_name, self.buffer)
            values = self.buffer
        if self.factor is not None:
            values = np.multiply(values, self.factor, out=self.buffer)
        self.target.set_value(self.target_name, values)


def _to_yaml(config: dict) -> str:
    """Write each list of numbers on one line, which is also easy to read in Rust or C."""
    return yaml.dump(config, sort_keys=False, default_flow_style=None, width=np.inf)


def _size(component: Bmi, name: str) -> int:
    return component.get_var_nbytes(name) // component.get_var_itemsize(name)


def _units(component: Bmi, name: str) -> Optional[str]:
    try:
        return component.get_var_units(name)
    except NotImplementedError:  # xmipy
        return None


class Coupler:
    """A set of connected components that run together."""

    def __init__(self, composition: dict, folder: Path):
        """Initialize all components, in the order in which they are listed.

        Arguments:
            composition: see the top of this module
            folder: where to write the configuration files of the components
        """
        folder.mkdir(parents=True, exist_ok=True)
        self.components: dict[str, Bmi] = {}
        for name, entry in composition["components"].items():
            config = dict(entry.get("config", {}))
            if "grid_from" in entry:
                config.update(_coordinates(self.components[entry["grid_from"]]))
            config_file = (folder / f"{name}.yaml").absolute()
            config_file.write_text(_to_yaml(config))

            component = create(entry["class"])
            component.initialize(str(config_file))
            self.components[name] = component

        self._set_initial_values(composition.get("initial_values", []))
        self.links = self._connect(composition.get("links", []))

        components = self.components.values()
        self.time = 0.0
        self.end_time = min(c.get_end_time() for c in components)
        self.due = {
            name: c.get_current_time() + c.get_time_step()
            for name, c in self.components.items()
        }

    def _set_initial_values(self, entries):
        """Set variables of a component to what is in a netCDF file, for a restart."""
        for entry in entries:
            component = self.components[entry["component"]]
            with xr.open_dataset(entry["file"]) as ds:
                for variable, name in entry["variables"].items():
                    values = ds[variable].values.astype("float64").ravel()
                    component.set_value(name, values)

    def _connect(self, explicit) -> dict[str, list[Link]]:
        """Find out where each component gets its inputs from.

        Without an explicit link, that is the one other component that has an output with
        the same name.
        """
        links: dict[str, list[Link]] = {name: [] for name in self.components}
        done = set()
        for link in explicit:
            source, source_name = link["from"].split(".", 1)
            target, target_name = link["to"].split(".", 1)
            args = (
                *(self.components[source], source_name),
                *(self.components[target], target_name),
            )
            links[target].append(Link(*args, link.get("factor")))
            done.add((target, target_name))

        outputs = {k: c.get_output_var_names() for k, c in self.components.items()}
        for target, component in self.components.items():
            for var in component.get_input_var_names():
                if (target, var) in done or var in outputs[target]:
                    continue  # a variable that is input and output is its own state
                sources = [k for k in outputs if var in outputs[k]]
                if len(sources) > 1:
                    raise ValueError(
                        f"{target} can get {var} from {sources}: add a link to choose"
                    )
                if sources:
                    source = self.components[sources[0]]
                    links[target].append(Link(source, var, component, var))
                else:
                    logger.warning(f"Nothing provides {var} to {target}")
        return links

    def update(self):
        """Update the component(s) that are the first to complete their time step.

        Each component keeps its own time step. It is updated when the clock of the
        coupler reaches the end of that step, with the inputs of that moment.
        Components that are due at the same time run in the order in which they are listed.
        """
        self.time = min(self.due.values())
        for name, component in self.components.items():
            if self.due[name] > self.time + EPSILON:
                continue
            for link in self.links[name]:
                link.transfer()
            component.update()
            now = component.get_current_time()
            # At its end, a component has nothing left to do
            at_end = now >= component.get_end_time() - EPSILON
            self.due[name] = np.inf if at_end else now + component.get_time_step()

    def run(self):
        """Run until the first component has reached its end."""
        while min(self.due.values()) <= self.end_time + EPSILON:
            self.update()

    def finalize(self):
        for component in self.components.values():
            component.finalize()


def _coordinates(component: Bmi) -> dict[str, list[float]]:
    shape = component.get_grid_shape(0, np.empty(2, dtype="int32"))
    x = component.get_grid_x(0, np.empty(shape[1]))
    y = component.get_grid_y(0, np.empty(shape[0]))
    return {"x": x.tolist(), "y": y.tolist()}


def run(composition: dict, folder: Path) -> Coupler:
    coupler = Coupler(composition, folder)
    coupler.run()
    coupler.finalize()
    return coupler
