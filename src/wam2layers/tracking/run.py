"""Track moisture, forward or backward in time."""

import logging
from itertools import pairwise
from pathlib import Path

import numpy as np
import xarray as xr
from xarray.core.coordinates import DatasetCoordinates

from wam2layers.config import Config
from wam2layers.tracking.core import (
    calculate_fz,
    stabilize_fluxes,
    track_step,
)
from wam2layers.tracking.io import (
    load_data,
    load_grid,
    load_tagging_region,
    output_path,
    write_output,
)
from wam2layers.tracking.shared import get_times, initialize_tagging_region
from wam2layers.utils.calendar import round_cftime
from wam2layers.utils.grid import get_grid_info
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
    grid = load_grid(config)
    output = xr.Dataset(
        {
            # Keep last state for a restart
            "s_track_upper_restart": xr.DataArray(0, coords=grid).astype("float32"),
            "s_track_lower_restart": xr.DataArray(0, coords=grid).astype("float32"),
            # Accumulated between output times
            **{
                name: xr.DataArray(0, coords=grid).astype("float32")
                for name in [*TRACKED[config.tracking_direction], "losses", "gains"]
            },
        }
    )

    if config.restart:
        # Reload last state from existing output
        ds = xr.open_dataset(output_path(get_times(config)[0], config)).isel(time=0)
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
    tracked = TRACKED[config.tracking_direction]

    progress_tracker = ProgressTracker(
        output,
        mode="backtrack" if backward else "forwardtrack",
        periodic_x=config.periodic_boundary,
    )

    times = get_times(config)
    previous_output_time = times[0]

    if isinstance(config.tagging_region, Path):
        tagging_region = load_tagging_region(config)
        tagging_region_stationary = tagging_region.ndim == 2
    else:
        lat, lon = grid["latitude"], grid["longitude"]
        bbox = config.tagging_region
        tagging_region = initialize_tagging_region(bbox, lat, lon)
        tagging_region_stationary = True

    a, dy, dx = get_grid_info(output)
    settings = {
        "area": a[:, None],
        "dt": config.timestep,
        "kvf": config.kvf,
        "periodic_x": config.periodic_boundary,
    }
    # The restart states are only updated when we write output
    s_track = np.stack(
        [output["s_track_lower_restart"].values, output["s_track_upper_restart"].values]
    )

    # Each timestep goes from t_start to t_end, in the direction of the tracking
    for t_start, t_end in pairwise(times):
        t0, t1 = sorted([t_start, t_end])  # always forward in time
        th = t0 + (t1 - t0) / 2

        # States at the start and end of the timestep, fluxes halfway
        s0, s1 = load_data(t0, config, "s"), load_data(t1, config, "s")
        precip, evap = load_data(th, config, "precip"), load_data(th, config, "evap")
        # Total flux through the side of a grid cell, instead of per m
        fx, fy = load_data(th, config, "fx") * dy, load_data(th, config, "fy") * dx

        # Load/update tagging mask
        tagging_mask = 0
        if config.tagging_start_date <= th <= config.tagging_end_date:
            if tagging_region_stationary:
                tagging_mask = tagging_region
            else:
                tagging_mask = load_tagging_region(config, t=t_start)

        # Apply a stability correction if needed
        s_start = s1 if backward else s0
        fx, fy, factor = stabilize_fluxes(fx, fy, s_start * a[:, None], config.timestep)
        for factor_in_layer in factor[::-1]:
            progress_tracker.track_stability_correction(
                xr.DataArray(factor_in_layer, grid), config, t_start
            )

        # Determine the vertical moisture flux
        fz = calculate_fz(fx, fy, precip, evap, s0, s1, **settings)

        # Rain leaves both layers, evaporation enters the lower one
        rain = precip * s_start / s_start.sum(axis=0)
        evaporation = np.stack([evap, 0 * evap])
        if backward:
            # Tagged rain enters, and evaporation leaves. The states are swapped, and all
            # fluxes change sign
            enters, leaves = np.asarray(tagging_mask) * rain, evaporation
            s_track, e_track, losses, gains = track_step(
                s_track, s1, s0, -fx, -fy, -fz, enters, leaves, **settings
            )
            output["tagged_precip"] += tagging_mask * precip * config.timestep
            output["e_track"] += e_track[0]
        else:
            # Tagged evaporation enters, and rain leaves
            enters, leaves = np.asarray(tagging_mask) * evaporation, rain
            s_track, p_track, losses, gains = track_step(
                s_track, s0, s1, fx, fy, fz, enters, leaves, **settings
            )
            output["tagged_evap"] += tagging_mask * evap * config.timestep
            output["p_track_lower"] += p_track[0]
            output["p_track_upper"] += p_track[1]
        output["losses"] += losses
        output["gains"] += gains

        # Daily output
        is_output_time = t_end == round_cftime(t_end, config.output_frequency, "floor")
        if is_output_time or t_end == times[-1]:
            output["s_track_lower_restart"].values = s_track[0].astype("float32")
            output["s_track_upper_restart"].values = s_track[1].astype("float32")
            progress_tracker.print_progress(t_end, output)
            progress_tracker.store_intermediate_states(output)
            write_output(output, previous_output_time, t_end, config)
            previous_output_time = t_end
            # Flush previous outputs
            output[[*tracked, "losses", "gains"]] *= 0

    logger.info("Experiment complete.")
