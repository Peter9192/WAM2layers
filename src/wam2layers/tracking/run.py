"""Track moisture, forward or backward in time."""

import logging
from itertools import pairwise
from pathlib import Path

import numpy as np
import xarray as xr
from xarray.core.coordinates import DatasetCoordinates

from wam2layers.config import Config
from wam2layers.tracking.core import track_step
from wam2layers.tracking.io import (
    load_data,
    load_tagging_region,
    output_path,
    write_output,
)
from wam2layers.tracking.shared import (
    both_layers,
    get_step,
    get_times,
    get_vertical_flux,
    initialize_tagging_region,
)
from wam2layers.utils.calendar import round_cftime
from wam2layers.utils.grid import get_cell_sizes
from wam2layers.utils.profiling import ProgressTracker

logger = logging.getLogger(__name__)

# Output variables with the moisture that is tagged, and where it is found again
TRACKED = {
    "backward": ["e_track", "tagged_precip"],
    "forward": ["p_track_upper", "p_track_lower", "tagged_evap"],
}


def initialize(config_file: Config) -> tuple[Config, xr.Dataset, DatasetCoordinates]:
    """Read config, region, and initial states."""
    logger.info(f"Initializing experiment with config file {config_file}")

    config = Config.from_yaml(config_file)

    # Initialize outputs as empty fields based on the input coords
    start = get_times(config)[0]
    grid = load_data(start, config, "states").coords
    names = [
        "s_track_upper_restart",
        "s_track_lower_restart",
    ]  # last state for a restart
    names += [*TRACKED[config.tracking_direction], "losses", "gains"]
    output = xr.Dataset(
        {name: xr.DataArray(0, coords=grid).astype("float32") for name in names}
    )

    if config.restart:
        # Reload last state from existing output
        ds = xr.open_dataset(output_path(start, config)).isel(time=0)
        output["s_track_upper_restart"].values = ds.s_track_upper_restart.values
        output["s_track_lower_restart"].values = ds.s_track_lower_restart.values

    logger.info(f"Output will be written to {config.output_folder.absolute()}.")
    return config, output, grid


#############################################################################
# With the correct import statements, the code in the function below could
# alternatively be be used as a script in a separate python file or notebook.
#############################################################################


def run_experiment(config_file: Config):
    """Run a tracking experiment from start to finish, forward or backward."""
    config, output, grid = initialize(config_file)
    backward = config.tracking_direction == "backward"
    area, _, _ = get_cell_sizes(grid)
    tracked = both_layers(output, "s_track_{}_restart") * area

    progress_tracker = ProgressTracker(
        output,
        mode="backtrack" if backward else "forwardtrack",
        periodic_x=config.periodic_boundary,
    )

    times = get_times(config)
    previous_output_time = times[0]
    longest = max(abs(t1 - t0).total_seconds() for t0, t1 in pairwise(times))
    if longest < config.timestep:
        logger.info(
            f"Timestep shortened from {config.timestep} to {longest:g} seconds, "
            "so that a whole number fits in the interval of the input"
        )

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
        for factor in step["flux_factor"][::-1]:
            progress_tracker.track_stability_correction(
                xr.DataArray(factor, grid), config, t_start
            )
        tracked, amounts = track_step(
            tracked,
            step,
            tagging_mask,
            backward=backward,
            mixing=config.kvf,
            periodic=config.periodic_boundary,
        )

        # Update output fields, in mm
        if backward:
            output["tagged_precip"] += amounts["tagged"] / area
            output["e_track"] += amounts["found"][0] / area
        else:
            output["tagged_evap"] += amounts["tagged"] / area
            output["p_track_lower"] += amounts["found"][0] / area
            output["p_track_upper"] += amounts["found"][1] / area
        output["losses"] += (amounts["left_domain"] + amounts["lost"]) / area
        output["gains"] += amounts["gained"] / area
        output["s_track_lower_restart"].values = tracked[0] / area
        output["s_track_upper_restart"].values = tracked[1] / area

        # Daily output
        is_output_time = t_end == round_cftime(t_end, config.output_frequency, "floor")
        if is_output_time or t_end == times[-1]:
            progress_tracker.print_progress(t_end, output)
            progress_tracker.store_intermediate_states(output)
            write_output(output, previous_output_time, t_end, config)
            previous_output_time = t_end
            # Flush previous outputs
            output[[*TRACKED[config.tracking_direction], "losses", "gains"]] *= 0

    logger.info("Experiment complete.")
