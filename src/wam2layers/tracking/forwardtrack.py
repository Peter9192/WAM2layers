import logging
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
    initialize_tagging_region,
    initialize_time,
)
from wam2layers.utils.calendar import cftime_from_timestamp, round_cftime
from wam2layers.utils.grid import get_cell_sizes
from wam2layers.utils.profiling import ProgressTracker

logger = logging.getLogger(__name__)


def initialize(config_file: Config) -> tuple[Config, xr.Dataset, DatasetCoordinates]:
    """Read config, region, and initial states."""
    logger.info(f"Initializing experiment with config file {config_file}")

    config = Config.from_yaml(config_file)

    # Initialize outputs as empty fields based on the input coords
    t = config.tracking_start_date
    grid = load_data(t, config, "states").coords
    output = xr.Dataset(
        {
            # Keep last state for a restart
            "s_track_upper_restart": xr.DataArray(0, coords=grid).astype("float32"),
            "s_track_lower_restart": xr.DataArray(0, coords=grid).astype("float32"),
            "p_track_upper": xr.DataArray(0, coords=grid).astype("float32"),
            "p_track_lower": xr.DataArray(0, coords=grid).astype("float32"),
            "tagged_evap": xr.DataArray(0, coords=grid).astype("float32"),
            "losses": xr.DataArray(0, coords=grid).astype("float32"),
            "gains": xr.DataArray(0, coords=grid).astype("float32"),
        }
    )

    if config.restart:
        # Reload last state from existing output
        date = config.tracking_start_date
        ds = xr.open_dataset(output_path(date, config)).isel(time=0)
        output["s_track_upper_restart"].values = ds.s_track_upper_restart.values
        output["s_track_lower_restart"].values = ds.s_track_lower_restart.values

    logger.info(f"Output will be written to {config.output_folder.absolute()}.")
    return config, output, grid


#############################################################################
# With the correct import statements, the code in the function below could
# alternatively be be used as a script in a separate python file or notebook.
#############################################################################


def run_experiment(config_file: Config):
    """Run a forwardtracking experiment from start to finish."""
    config, output, grid = initialize(config_file)
    area, _, _ = get_cell_sizes(grid)
    tracked = both_layers(output, "s_track_{}_restart") * area

    progress_tracker = ProgressTracker(
        output, mode="forwardtrack", periodic_x=config.periodic_boundary
    )

    t0, th, t1, dt = initialize_time(config, direction="forward")
    previous_output_time = t0

    if isinstance(config.tagging_region, Path):
        tagging_region = load_tagging_region(config)
        tagging_region_stationary = tagging_region.ndim == 2
    else:
        lat, lon = grid["latitude"], grid["longitude"]
        bbox = config.tagging_region
        tagging_region = initialize_tagging_region(bbox, lat, lon)
        tagging_region_stationary = True

    while t1 <= cftime_from_timestamp(config.tracking_end_date, config.calendar):
        S0 = load_data(t0, config, "states")
        F = load_data(th, config, "fluxes")
        S1 = load_data(t1, config, "states")

        # Load/update tagging mask
        tagging_mask = np.zeros(tracked.shape[1:])
        if (
            cftime_from_timestamp(config.tagging_start_date, config.calendar)
            <= th
            <= cftime_from_timestamp(config.tagging_end_date, config.calendar)
        ):
            if tagging_region_stationary:
                tagging_mask = np.asarray(tagging_region)
            else:
                tagging_mask = load_tagging_region(config, t=t0).values

        # Follow the tracked water for one timestep, in kg per grid cell
        step = get_step(F, S0, S1, config)
        for factor in step["flux_factor"][::-1]:
            progress_tracker.track_stability_correction(
                xr.DataArray(factor, grid), config, t0
            )
        tracked, amounts = track_step(
            tracked,
            step,
            tagging_mask,
            backward=False,
            mixing=config.kvf,
            periodic=config.periodic_boundary,
        )

        # Update output fields, in mm
        output["tagged_evap"] += amounts["tagged"] / area
        output["p_track_lower"] += amounts["found"][0] / area
        output["p_track_upper"] += amounts["found"][1] / area
        output["losses"] += (amounts["left_domain"] + amounts["lost"]) / area
        output["gains"] += amounts["gained"] / area
        output["s_track_lower_restart"].values = tracked[0] / area
        output["s_track_upper_restart"].values = tracked[1] / area

        t1 += dt
        th += dt
        t0 += dt

        # Daily output
        is_output_time = t0 == round_cftime(t0, config.output_frequency, "floor")
        is_final_step = t1 > config.tracking_end_date
        if is_output_time or is_final_step:
            progress_tracker.print_progress(t0, output)
            progress_tracker.store_intermediate_states(output)
            write_output(output, previous_output_time, t0, config)
            previous_output_time = t0
            # Flush previous outputs
            output[
                ["p_track_upper", "p_track_lower", "tagged_evap", "losses", "gains"]
            ] *= 0

    logger.info("Experiment complete.")
