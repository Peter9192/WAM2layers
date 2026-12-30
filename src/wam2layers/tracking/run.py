"""Track moisture, forward or backward in time."""

import logging
from itertools import pairwise
from pathlib import Path

import numpy as np

from wam2layers import __version__
from wam2layers.config import Config
from wam2layers.tracking.core import combine, get_budget, make_output, track_step
from wam2layers.tracking.io import (
    load_data,
    load_tagging_region,
    output_path,
    read_output,
    write_output,
)
from wam2layers.tracking.shared import (
    get_step,
    get_times,
    get_vertical_flux,
    initialize_tagging_region,
)
from wam2layers.utils.calendar import round_cftime
from wam2layers.utils.grid import get_cell_sizes

logger = logging.getLogger(__name__)


def run_experiment(config_file: str | Path):
    """Track moisture, with the settings of a config file."""
    config = Config.from_yaml(config_file)
    logger.info(f"Output will be written to {config.output_folder}.")

    times = get_times(config)
    previous_output_time = times[0]
    longest = max(abs(t1 - t0).total_seconds() for t0, t1 in pairwise(times))
    if longest < config.timestep:
        logger.info(
            f"Timestep shortened from {config.timestep} to {longest:g} seconds, "
            "so that a whole number fits in the interval of the input"
        )

    # Start without tracked water in the atmosphere, or with that of an earlier run
    backward = config.tracking_direction == "backward"
    grid = load_data(times[0], config, "states")
    area, _, _ = get_cell_sizes(grid)
    tracked = np.zeros((2, *grid.s_lower.shape))
    restart = None
    if config.restart:
        restart = read_output(
            output_path(config.output_folder, config.tracking_direction, times[0])
        )
        tracked = restart.in_atmosphere.values * area

    # Totals in kg since the last output file, and the output since the start of this run
    totals, since_start = {}, None
    flux_factor = np.ones(tracked.shape[1:])

    if isinstance(config.tagging_region, Path):
        tagging_region = load_tagging_region(config)
        tagging_region_stationary = tagging_region.ndim == 2
    else:
        lat, lon = grid["latitude"], grid["longitude"]
        bbox = config.tagging_region
        tagging_region = initialize_tagging_region(bbox, lat, lon)
        tagging_region_stationary = True

    # Each timestep goes from t_start to t_end, in the direction of the tracking
    for t_start, t_end in pairwise(times):
        t0, t1 = sorted([t_start, t_end])  # always forward in time
        th = t0 + (t1 - t0) / 2

        # How much water moves: the average in the interval of the input
        first = round_cftime(th, config.input_frequency, "floor")
        last = round_cftime(th, config.input_frequency, "ceil")
        F = load_data(th, config, "fluxes")
        before = load_data(first, config, "states")
        after = load_data(last, config, "states")
        length = (last - first).total_seconds()
        fz = get_vertical_flux(F, before, after, length, config)

        # The amount of water changes linearly in time
        S0 = load_data(t0, config, "states")
        S1 = load_data(t1, config, "states")

        # Load/update tagging mask
        tagging_mask = np.zeros(tracked.shape[1:])
        if config.tagging_start_date <= th <= config.tagging_end_date:
            if tagging_region_stationary:
                tagging_mask = np.asarray(tagging_region)
            else:
                tagging_mask = load_tagging_region(config, t=t_start).values

        # Follow the tracked water for one timestep, in kg per grid cell
        step = get_step(F, fz, S0, S1, (t1 - t0).total_seconds(), config)
        tracked, amounts = track_step(
            tracked,
            step,
            tagging_mask,
            backward=backward,
            mixing=config.kvf,
            periodic=config.periodic_boundary,
        )
        for name, water in amounts.items():
            totals[name] = totals.get(name, 0) + water
        flux_factor = np.minimum(flux_factor, step["flux_factor"].min(axis=0))

        # Daily output
        is_output_time = t_end == round_cftime(t_end, config.output_frequency, "floor")
        if is_output_time or t_end == times[-1]:
            totals["in_atmosphere"] = tracked
            period = grid.assign_coords(time=sorted([previous_output_time, t_end]))
            output = make_output(totals, period, config.tracking_direction)
            output["flux_factor"] = (["latitude", "longitude"], flux_factor)
            output = output.assign_attrs(
                version=__version__,
                input=grid.attrs.get("source", "unknown"),
                timestep=config.timestep,
                mixing=config.kvf,
                periodic=str(config.periodic_boundary),
                WAM2Layers_config=config.to_string(),
            )
            write_output(output, config.output_folder)

            # Show where the tagged water is now
            since_start = combine([since_start, output]) if since_start else output
            log_progress(since_start, restart)

            previous_output_time = t_end
            totals, flux_factor = {}, np.ones(flux_factor.shape)

    # Warn if the timestep was too long
    limited = float((since_start.flux_factor < 1).mean())
    if limited:
        logger.warning(
            f"At times, the moisture flux was too strong for this timestep in {limited:.1%} of "
            f"the grid cells, so we limited it, to {float(since_start.flux_factor.min()):.0%} at "
            "the lowest. A shorter timestep prevents this. See flux_factor in the output files."
        )
    logger.info("Experiment complete.")


def log_progress(output, restart):
    """Tell where the tagged water went, since the start of this run."""
    budget = get_budget(output, restart)
    time = output.start if output.direction == "backward" else output.end
    parts = [
        f"{percent:.2f}% {name.replace('_', ' ')}" for name, percent in budget.items()
    ]
    balance = sum(budget.values()) - 2 * budget["gained"]  # it came in, not out
    limited = float((output.flux_factor < 1).mean())
    logger.info(
        f"{time.item()}: of all tagged water, {', '.join(parts)} (balance {balance:.2f}%). "
        f"Moisture flux limited at least once in {limited:.1%} of the grid cells"
    )
