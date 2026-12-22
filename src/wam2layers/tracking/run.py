"""Track moisture, forward or backward in time."""

import logging
from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pandas as pd
import wherefrom
import xarray as xr

from wam2layers.config import Config
from wam2layers.tracking.grid import cell_sizes, edge_of_domain
from wam2layers.tracking.io import (
    load_grid,
    load_tagging_region,
    open_fluxes,
    open_states,
    output_path,
    write_output,
)
from wam2layers.tracking.progress import Progress, StabilityWarnings
from wam2layers.utils.calendar import CfDateTime, round_cftime

logger = logging.getLogger(__name__)

UPPER, LOWER = 0, 1

# Evaporation and precipitation should count when the vertical flux closes the moisture balance.
# So far they didn't: a mistake in the units made them about a billion times too small. Setting
# this to True corrects that, and changes the results of the test cases by 1 to 6%.
SURFACE_FLUXES_IN_VERTICAL_FLUX = False


def time_steps(config: Config) -> Iterator[tuple[CfDateTime, CfDateTime, bool]]:
    """All steps in the order in which we do them: from t0 to t1, and whether to write output.

    Backward tracking starts with the last step, but t0 is before t1 there as well.
    """
    dt = pd.Timedelta(seconds=config.timestep)
    backward = config.tracking_direction == "backward"
    t0 = config.tracking_end_date - dt if backward else config.tracking_start_date
    while config.tracking_start_date <= t0 and t0 + dt <= config.tracking_end_date:
        now = t0 if backward else t0 + dt
        after = t0 - dt if backward else t0 + dt
        is_last = after < config.tracking_start_date or after + dt > config.tracking_end_date
        is_output_time = now == round_cftime(now, config.output_frequency, "floor")
        yield t0, t0 + dt, is_output_time or is_last
        t0 = after


def output_times(config: Config) -> list[CfDateTime]:
    """The times for which a run writes an output file, in increasing order."""
    backward = config.tracking_direction == "backward"
    return sorted(t0 if backward else t1 for t0, t1, is_output in time_steps(config) if is_output)


def horizontal_flows(
    fluxes: dict[str, np.ndarray], storage: np.ndarray, sizes, config: Config
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flows [kg/s] through the sides of the grid cells, and how much they had to be reduced.

    The reduction is needed when water would move further than one grid cell in a time step.
    """
    _, dy, dx = sizes
    flow_x = np.stack([fluxes["fx_upper"], fluxes["fx_lower"]]) * dy
    # Latitude decreases with the row number, so a flow to the north is negative
    flow_y = np.stack([fluxes["fy_upper"], fluxes["fy_lower"]]) * -dx
    total = np.abs(flow_x) + np.abs(flow_y)
    # TODO: make 1/2 configurable?
    limit = 0.5 * storage / config.timestep
    correction = np.divide(limit, total, out=np.ones(total.shape), where=total > limit)
    x, y = wherefrom.to_faces(
        flow_x * correction, flow_y * correction, config.periodic_boundary
    )
    return x, y, correction


def add_vertical_flows(
    x, y, fluxes: dict[str, np.ndarray], storage, next_storage, area, config: Config
) -> wherefrom.Flows:
    """Complete the flows [kg/s] with evaporation, precipitation, and the vertical flux.

    The vertical flux is what closes the moisture balance. The result is for the real world,
    forward in time. `storage` is that at the start of the step in the direction of tracking.
    """
    evap = np.stack([np.zeros_like(fluxes["evap"]), fluxes["evap"]]) * area

    def precip_from(water):
        """Precipitation comes from both layers, in proportion to the water that they have."""
        return fluxes["precip"] * area * water / water.sum(axis=0)

    backward = config.tracking_direction == "backward"
    s0, s1 = (next_storage, storage) if backward else (storage, next_storage)
    known = wherefrom.Flows(x, y, periodic=config.periodic_boundary)
    if SURFACE_FLUXES_IN_VERTICAL_FLUX:
        known = replace(known, entering=evap, leaving=precip_from((s0 + s1) / 2))
    vertical = wherefrom.infer_exchange(s0, s1, known, config.timestep, config.kvf)
    return replace(known, z=vertical, entering=evap, leaving=precip_from(storage))


def run_experiment(config_file) -> None:
    """Run a tracking experiment from start to finish."""
    logger.info(f"Initializing experiment with config file {config_file}")
    config = Config.from_yaml(config_file)
    backward = config.tracking_direction == "backward"
    logger.info(f"Output will be written to {config.output_folder.absolute()}.")

    grid = load_grid(config)
    with open_states(config) as states, open_fluxes(config) as fluxes:
        sizes = cell_sizes(grid)
        area = sizes[0]
        edge = edge_of_domain(area, grid, config.periodic_boundary)
        tagging_region = load_tagging_region(config, grid)
        progress = Progress(config)
        stability = StabilityWarnings(config, grid)

        tracked = np.zeros((2, *edge.shape))
        if config.restart:
            tracked = load_restart(config) * area
        output = dict.fromkeys(["entered", "left", "escaped", "lost", "gained"], 0.0)

        for t0, t1, is_output_time in time_steps(config):
            now, after = (t1, t0) if backward else (t0, t1)
            storage, next_storage = states(now) * area, states(after) * area
            fluxes_between = fluxes(t0 + (t1 - t0) / 2)

            x, y, correction = horizontal_flows(fluxes_between, storage, sizes, config)
            stability(correction, now)
            flows = add_vertical_flows(
                x, y, fluxes_between, storage, next_storage, area, config
            )

            tag = 0.0
            if config.tagging_start_date <= now <= config.tagging_end_date:
                tag = tagging_region(now)

            # Backward tracking is the same as forward tracking with everything reversed: then
            # we tag precipitation instead of evaporation, and evaporation takes water away.
            step = wherefrom.step(
                tracked,
                storage,
                flows.reversed() if backward else flows,
                config.timestep,
                tag,
                next_storage,
                stir=config.kvf,
                absorbing=edge,
            )
            tracked = step.tagged
            for name in output:
                output[name] = output[name] + getattr(step, name)

            if is_output_time:
                progress(after, tracked, output)
                write_output(to_dataset(tracked, output, area, grid, config), after, config)
                output = dict.fromkeys(output, 0.0)

    logger.info("Experiment complete.")


def to_dataset(tracked, output, area, grid, config: Config) -> xr.Dataset:
    """Collect the output fields, in kg/m2."""
    fields = {
        "s_track_upper_restart": tracked[UPPER],
        "s_track_lower_restart": tracked[LOWER],
    }
    if config.tracking_direction == "backward":
        fields["e_track"] = output["left"][LOWER]
        fields["tagged_precip"] = output["entered"].sum(axis=0)
    else:
        fields["p_track_upper"] = output["left"][UPPER]
        fields["p_track_lower"] = output["left"][LOWER]
        fields["tagged_evap"] = output["entered"].sum(axis=0)
    fields["losses"] = output["escaped"] + output["lost"]
    fields["gains"] = output["gained"]
    return xr.Dataset(
        {name: (("latitude", "longitude"), field / area) for name, field in fields.items()},
        coords=grid,
    )


def load_restart(config: Config) -> np.ndarray:
    """Tracked water at the start of this run, from the output of an earlier one, in kg/m2."""
    backward = config.tracking_direction == "backward"
    start = config.tracking_end_date if backward else config.tracking_start_date
    with xr.open_dataset(output_path(start, config)) as ds:
        ds = ds.squeeze("time").load()
        return np.stack([ds.s_track_upper_restart, ds.s_track_lower_restart]).astype(float)
