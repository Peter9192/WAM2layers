import logging
from pathlib import Path

import numpy as np
import xarray as xr
from xarray.core.coordinates import DatasetCoordinates

from wam2layers.config import Config
from wam2layers.tracking.core import (
    calculate_fz,
    stabilize_fluxes,
    stack_layers,
    track_step,
)
from wam2layers.tracking.io import (
    load_data,
    load_tagging_region,
    output_path,
    write_output,
)
from wam2layers.tracking.shared import initialize_tagging_region, initialize_time
from wam2layers.utils.calendar import cftime_from_timestamp, round_cftime
from wam2layers.utils.grid import get_grid_info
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

    while t1 <= cftime_from_timestamp(config.tracking_end_date, config.calendar):
        S0 = load_data(t0, config, "states")
        F = load_data(th, config, "fluxes")
        S1 = load_data(t1, config, "states")

        # Plain numpy arrays for the calculations
        s0, s1 = stack_layers(S0, "s"), stack_layers(S1, "s")
        precip, evap = F["precip"].values, F["evap"].values
        # Total flux through the side of a grid cell, instead of per m
        fx, fy = stack_layers(F, "fx") * dy, stack_layers(F, "fy") * dx

        # Load/update tagging mask
        tagging_mask = 0
        if (
            cftime_from_timestamp(config.tagging_start_date, config.calendar)
            <= th
            <= cftime_from_timestamp(config.tagging_end_date, config.calendar)
        ):
            if tagging_region_stationary:
                tagging_mask = tagging_region
            else:
                tagging_mask = load_tagging_region(config, t=t0)

        # Apply a stability correction if needed
        fx, fy, factor = stabilize_fluxes(fx, fy, s0 * a[:, None], config.timestep)
        for factor_in_layer in factor[::-1]:
            progress_tracker.track_stability_correction(
                xr.DataArray(factor_in_layer, grid), config, t0
            )

        # Determine the vertical moisture flux
        fz = calculate_fz(fx, fy, precip, evap, s0, s1, **settings)

        # Tagged evaporation enters the lower layer, and it rains from both layers
        rain = precip * s0 / s0.sum(axis=0)
        enters = np.stack([np.asarray(tagging_mask) * evap, 0 * evap])
        s_track, p_track, losses, gains = track_step(
            s_track, s0, s1, fx, fy, fz, enters, rain, **settings
        )
        output["tagged_evap"] += tagging_mask * evap * config.timestep
        output["p_track_lower"] += p_track[0]
        output["p_track_upper"] += p_track[1]
        output["losses"] += losses
        output["gains"] += gains
        t1 += dt
        th += dt
        t0 += dt

        # Daily output
        is_output_time = t0 == round_cftime(t0, config.output_frequency, "floor")
        is_final_step = t1 > config.tracking_end_date
        if is_output_time or is_final_step:
            output["s_track_lower_restart"].values = s_track[0].astype("float32")
            output["s_track_upper_restart"].values = s_track[1].astype("float32")
            progress_tracker.print_progress(t0, output)
            progress_tracker.store_intermediate_states(output)
            write_output(output, previous_output_time, t0, config)
            previous_output_time = t0
            # Flush previous outputs
            output[
                ["p_track_upper", "p_track_lower", "tagged_evap", "losses", "gains"]
            ] *= 0

    logger.info("Experiment complete.")
