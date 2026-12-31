"""Track moisture, forward or backward in time, with the settings of a config file."""

import logging
from math import ceil
from pathlib import Path

from wam2layers.config import Config
from wam2layers.tracking import core, io
from wam2layers.utils.calendar import as_cftime, cut_period

logger = logging.getLogger(__name__)


def run_experiment(config_file):
    """Track moisture, with the settings of a config file."""
    config = Config.from_yaml(config_file)
    logger.info(f"Output will be written to {config.output_folder}.")

    # Look at the first day of the input, for the grid and the times
    files = f"{config.preprocessed_data_folder}/{io.FILE}"
    first_day = io.open_input(files, config.tracking_start_date)
    grid = io.select_domain(first_day, config.tracking_domain)
    log_about_input(first_day, config.timestep)

    # Files can have different calendars, so all days follow the first
    calendar = first_day.time.dt.calendar
    start = as_cftime(config.tracking_start_date, calendar)
    end = as_cftime(config.tracking_end_date, calendar)

    # Load the tagging region
    region = io.load_region(config.tagging_region, grid)
    if str(config.tagging_region).endswith(".shp"):
        # So that you can check what we made of it
        debug = Path(config.output_folder) / "debug"
        debug.mkdir(exist_ok=True, parents=True)
        region.to_netcdf(debug / "tagging_region.nc")

    # Start without tracked water in the atmosphere, or with that of an earlier run
    backward = config.tracking_direction == "backward"
    restart = None
    if config.restart:
        began = end if backward else start
        restart = io.read_output(
            io.output_path(config.output_folder, config.tracking_direction, began)
        )

    # Go through the periods of the output files. Backward, the last one comes first
    order = -1 if backward else 1
    output, since_start = restart, None
    for period in cut_period(start, end, config.output_frequency)[::order]:
        # Track one day at a time, to save memory. Each continues from the output of the last
        outputs = []
        for day in cut_period(*period, "1D")[::order]:
            wam_input = io.read_input(files, *day, config.tracking_domain, calendar)
            tags = core.create_tags(
                region, wam_input, config.tagging_start_date, config.tagging_end_date
            )
            output = core.track(
                wam_input,
                rain=tags if backward else None,
                evaporation=None if backward else tags,
                previous=output,
                timestep=config.timestep,
                mixing=config.kvf,
                periodic=config.periodic_boundary,
            )
            outputs.append(output)

        # Write the total of these days
        total = core.combine(outputs)
        total.attrs["WAM2Layers_config"] = config.to_string()
        io.write_output(total, config.output_folder)

        # Show where the tagged water is now
        since_start = core.combine([since_start, total]) if since_start else total
        log_progress(since_start, restart)

    # Warn if the timestep was too long
    limited = float((since_start.flux_factor < 1).mean())
    if limited:
        logger.warning(
            f"At times, the moisture flux was too strong for this timestep in {limited:.1%} of "
            f"the grid cells, so we limited it, to {float(since_start.flux_factor.min()):.0%} at "
            "the lowest. A shorter timestep prevents this. See flux_factor in the output files."
        )
    logger.info("Experiment complete.")


def log_about_input(first_day, timestep):
    """Tell if the timestep doesn't fit in the input."""
    times = first_day.indexes["time"]
    step = (times[1] - times[0]).total_seconds() if len(times) > 1 else 0
    if step % timestep:
        logger.info(
            f"Timestep shortened from {timestep} to {step / ceil(step / timestep):g} seconds, "
            "so that a whole number fits in the interval of the input"
        )


def log_progress(output, restart):
    """Tell where the tagged water went, since the start of this run."""
    budget = core.get_budget(output, restart)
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
