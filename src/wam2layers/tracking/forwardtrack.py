import logging
from pathlib import Path

import numpy as np
import xarray as xr
from xarray.core.coordinates import DatasetCoordinates

from wam2layers.config import Config
from wam2layers.tracking.core import (
    calculate_fz,
    stabilize_fluxes,
    step,
)
from wam2layers.tracking.io import (
    load_data,
    load_tagging_region,
    output_path,
    write_output,
)
from wam2layers.tracking.shared import initialize_tagging_region, initialize_time
from wam2layers.utils.calendar import cftime_from_timestamp, round_cftime
from wam2layers.utils.grid import get_grid_info, stagger_x, stagger_y
from wam2layers.utils.profiling import ProgressTracker

logger = logging.getLogger(__name__)


def forwardtrack(
    F,
    S1,
    S0,
    region,
    output,
    config: Config,
):
    a, dy, dx = get_grid_info(F)

    bc = config.periodic_boundary
    layers = ["lower", "upper"]
    s_track = np.array([output[f"s_track_{i}_restart"] for i in layers])
    s0 = np.array([S0[f"s_{i}"] for i in layers])
    s1 = np.array([S1[f"s_{i}"] for i in layers])
    fx = np.array([stagger_x(F[f"fx_{i}"].values, bc) for i in layers])
    fy = np.array([stagger_y(F[f"fy_{i}"].values, bc) for i in layers])
    fz = F["f_vert"].values

    # All moisture evaporates from the lower layer, and rain comes from both
    evap = np.array([F["evap"], 0 * F["evap"]])
    precip = F["precip"].values * s0 / s0.sum(axis=0)

    tagged = np.asarray(region) * evap
    s_track, tracked, losses, gains = step(
        s_track,
        s0,
        s1,
        fx,
        fy,
        fz,
        tagged,
        precip,
        a[:, None],
        config.timestep,
        config.kvf,
        bc,
    )

    # Update output fields
    output["tagged_evap"] += region * F["evap"].values * config.timestep
    output["p_track_lower"] += tracked[0]
    output["p_track_upper"] += tracked[1]
    output["s_track_lower_restart"].values = s_track[0]
    output["s_track_upper_restart"].values = s_track[1]
    output["losses"] += losses
    output["gains"] += gains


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

        # We need the gradient of the flux, so divide by grid spacing
        a, dy, dx = get_grid_info(F)
        for level in ["upper", "lower"]:
            # Convert to accumulations for budget calculations
            F["fx_" + level] *= dy
            F["fy_" + level] *= dx

        # Load/update tagging mask
        tagging_mask = 0
        if (
            cftime_from_timestamp(config.tagging_start_date, config.calendar)
            <= t0
            <= cftime_from_timestamp(config.tagging_end_date, config.calendar)
        ):
            if tagging_region_stationary:
                tagging_mask = tagging_region
            else:
                tagging_mask = load_tagging_region(config, t=t0)

        # Apply a stability correction if needed
        stabilize_fluxes(F, S0, progress_tracker, config, t0)

        # Determine the vertical moisture flux
        F["f_vert"] = calculate_fz(
            F, S0, S1, config.timestep, config.kvf, config.periodic_boundary
        )

        # TODO: consider changing signature to F, S0, S1
        # Inside forwardtrack the "output" dictionary is updated
        forwardtrack(F, S1, S0, tagging_mask, output, config)
        t1 += dt
        th += dt
        t0 += dt

        # Daily output
        is_output_time = t0 == round_cftime(t0, config.output_frequency, "floor")
        is_final_step = t1 > config.tracking_end_date
        if is_output_time or is_final_step:
            progress_tracker.print_progress(t0, output)
            progress_tracker.store_intermediate_states(output)
            write_output(output, t0, config)
            # Flush previous outputs
            output[
                ["p_track_upper", "p_track_lower", "tagged_evap", "losses", "gains"]
            ] *= 0

    logger.info("Experiment complete.")
