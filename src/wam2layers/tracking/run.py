"""Track moisture, forward or backward in time."""

import logging
from functools import partial
from itertools import pairwise

import numpy as np
import xarray as xr
from xarray.core.coordinates import DatasetCoordinates

from wam2layers.config import Config
from wam2layers.tracking.core import (
    limit_fz,
    stabilize_fluxes,
    track_step,
)
from wam2layers.tracking.io import (
    GetInput,
    get_bbox,
    input_from_files,
    load_data,
    load_grid,
    load_tagging_region,
    load_transport,
    output_path,
    read_input,
    write_output,
)
from wam2layers.tracking.shared import get_times
from wam2layers.utils.calendar import round_cftime
from wam2layers.utils.grid import get_grid_info
from wam2layers.utils.profiling import ProgressTracker

logger = logging.getLogger(__name__)

# Output variables with the moisture that is tagged, and where it is found again
TRACKED = {
    "backward": ["e_track", "tagged_precip"],
    "forward": ["p_track_upper", "p_track_lower", "tagged_evap"],
}


def initialize(
    config_file: Config, get_input: GetInput | None = None
) -> tuple[Config, DatasetCoordinates, np.ndarray]:
    """Return the config, the grid, and the tracked moisture to start with."""
    logger.info(f"Initializing experiment with config file {config_file}")

    config = Config.from_yaml(config_file)
    grid = load_grid(config, get_input)
    s_track = np.zeros((2, grid["latitude"].size, grid["longitude"].size), "float32")

    if config.restart:
        # Reload last state from existing output
        ds = xr.open_dataset(output_path(get_times(config)[0], config)).isel(time=0)
        s_track = np.stack(
            [ds.s_track_lower_restart.values, ds.s_track_upper_restart.values]
        )

    logger.info(f"Output will be written to {config.output_folder.absolute()}.")
    return config, grid, s_track


#############################################################################
# With the correct import statements, the code in the function below could
# alternatively be be used as a script in a separate python file or notebook.
#############################################################################


def run_experiment(config_file: Config, get_input: GetInput | None = None):
    """Run a tracking experiment from start to finish, forward or backward.

    The input comes from the preprocessed files. To preprocess on the fly instead, give a
    function that returns the input at a given time, such as `prepare` in one of the scripts
    in `wam2layers.scripts`. The folder with preprocessed data is then not used.
    """
    config, grid, s_track = initialize(config_file, get_input)
    get_input = get_input or input_from_files(config)
    read = partial(read_input, get_input=get_input, bbox=get_bbox(config))
    frequency, periodic_x = config.input_frequency, config.periodic_boundary
    backward = config.tracking_direction == "backward"
    progress_tracker = ProgressTracker(config, grid, s_track)

    # Accumulated between output times
    output = {
        name: np.zeros(s_track[0].shape, "float32")
        for name in [*TRACKED[config.tracking_direction], "losses", "gains"]
    }

    times = get_times(config)
    longest = max(abs(t1 - t0).total_seconds() for t0, t1 in pairwise(times))
    if longest < config.timestep:
        logger.info(
            f"Timestep shortened from {config.timestep} to {longest:g} seconds, so that "
            f"a whole number fits in the interval of the input ({config.input_frequency})"
        )
    previous_output_time = times[0]
    tagging_region = load_tagging_region(config, grid)

    a, dy, dx = get_grid_info(xr.Dataset(coords=grid))
    settings = {"area": a[:, None], "periodic_x": periodic_x}

    # Each timestep goes from t_start to t_end, in the direction of the tracking
    for t_start, t_end in pairwise(times):
        t0, t1 = sorted([t_start, t_end])  # always forward in time
        th = t0 + (t1 - t0) / 2
        dt = (t1 - t0).total_seconds()
        step_settings = settings | {"dt": dt, "kvf": config.kvf}

        # How much water moves: averages over the interval of the input. In total through
        # the side of a grid cell, instead of per m
        fx, fy, fz = load_transport(th, read, frequency, grid, periodic_x)
        fx, fy = fx * dy, fy * dx
        precip = load_data(th, read, frequency, "precip")
        evap = load_data(th, read, frequency, "evap")

        # How much water there is, at the start and end of the timestep
        s0 = load_data(t0, read, frequency, "s")
        s1 = load_data(t1, read, frequency, "s")

        # Only tag during the tagging period. The region can move
        tagging_mask = np.float64(0)  # a plain 0 would continue in single precision
        if config.tagging_start_date <= th <= config.tagging_end_date:
            region = tagging_region
            if "time" in region.dims:
                region = region.sel(time=t_start, method="nearest")
            tagging_mask = region.values

        # In one timestep, only a part of the water in a cell can move
        s_start = s1 if backward else s0
        fx, fy, factor = stabilize_fluxes(fx, fy, s_start * a[:, None], dt)
        fz = limit_fz(fz, s0, s1, dt, config.kvf)
        for factor_in_layer in factor[::-1]:
            progress_tracker.track_stability_correction(factor_in_layer, t_start)

        # Rain leaves both layers, evaporation enters the lower one
        rain = precip * s_start / s_start.sum(axis=0)
        evaporation = np.stack([evap, 0 * evap])
        if backward:
            # Tagged rain enters, and evaporation leaves. The states are swapped, and all
            # fluxes change sign
            enters, leaves = tagging_mask * rain, evaporation
            s_track, e_track, losses, gains = track_step(
                s_track, s1, s0, -fx, -fy, -fz, enters, leaves, **step_settings
            )
            output["tagged_precip"] += tagging_mask * precip * dt
            output["e_track"] += e_track[0]
        else:
            # Tagged evaporation enters, and rain leaves
            enters, leaves = tagging_mask * evaporation, rain
            s_track, p_track, losses, gains = track_step(
                s_track, s0, s1, fx, fy, fz, enters, leaves, **step_settings
            )
            output["tagged_evap"] += tagging_mask * evap * dt
            output["p_track_lower"] += p_track[0]
            output["p_track_upper"] += p_track[1]
        output["losses"] += losses
        output["gains"] += gains

        # Daily output
        is_output_time = t_end == round_cftime(t_end, config.output_frequency, "floor")
        if is_output_time or t_end == times[-1]:
            progress_tracker.print_progress(t_end, output, s_track)
            write_output(output, s_track, grid, previous_output_time, t_end, config)
            previous_output_time = t_end
            for accumulated in output.values():
                accumulated[:] = 0

    logger.info("Experiment complete.")
