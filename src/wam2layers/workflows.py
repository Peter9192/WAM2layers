"""Complete workflows: from files, through all steps, to files again.

These functions show how to combine the functions in the rest of the package. The command line
in `cli.py` only calls them.
"""

import logging
from math import ceil
from pathlib import Path

import pandas as pd

from wam2layers import io, tracking
from wam2layers.analysis import visualization
from wam2layers.analysis.report import create_report
from wam2layers.config import Config
from wam2layers.preprocessing import run_in_parallel
from wam2layers.scripts import arco_era5, era5_model_levels
from wam2layers.utils.calendar import as_cftime, cut_period

logger = logging.getLogger(__name__)


def prep_experiment(config_file, script):
    """Run a script that prepares data, with the settings of a config file."""
    config = Config.from_yaml(config_file)
    if pd.Timedelta(config.input_frequency) != script.INTERVAL:
        logger.warning(
            f"This data has an interval of {script.INTERVAL}, but input_frequency in your "
            f"config file is {config.input_frequency}. Update it before you start tracking"
        )
    if (config.level_type == "model_levels") != (script is era5_model_levels):
        raise ValueError("For this data, level_type should be pressure_levels")

    settings = {
        "output": config.preprocessed_data_folder,
        "levels": None if config.levels == "All" else config.levels,
        "boundary": (config.pressure_boundary_factor, config.pressure_boundary_offset),
    }
    if script is era5_model_levels:
        settings["boundary"] = config.level_layer_boundary
    if script is not arco_era5:  # that comes from the cloud
        settings["files"] = config.filename_template

    start = config.preprocess_start_date.isoformat()
    end = config.preprocess_end_date.isoformat()
    if config.parallel_preprocess:
        settings |= {
            "processes": config.parallel_processes,
            "calendar": config.calendar,
        }
        run_in_parallel(script.main, start, end, **settings)
    else:
        script.main(start, end, **settings)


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
            tags = tracking.create_tags(
                region, wam_input, config.tagging_start_date, config.tagging_end_date
            )
            output = tracking.track(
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
        total = tracking.combine(outputs)
        total.attrs["WAM2Layers_config"] = config.to_string()
        io.write_output(total, config.output_folder)

        # Show where the tagged water is now
        since_start = tracking.combine([since_start, total]) if since_start else total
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
    """Tell if the input is from an older version, or if the timestep doesn't fit in it."""
    if "fz" not in first_day:
        logger.warning(
            "This input was made with an older version of WAM2layers, and doesn't have the "
            "vertical flux yet. It is now calculated during tracking, which is slower. This "
            "may stop working in a future version, so we recommend to preprocess your data "
            "again. See https://github.com/WAM2layers/WAM2layers/blob/main/CHANGELOG.md"
        )

    times = first_day.indexes["time"]
    step = (times[1] - times[0]).total_seconds() if len(times) > 1 else 0
    if step % timestep:
        logger.info(
            f"Timestep shortened from {timestep} to {step / ceil(step / timestep):g} seconds, "
            "so that a whole number fits in the interval of the input"
        )


def log_progress(output, restart):
    """Tell where the tagged water went, since the start of this run."""
    budget = tracking.get_budget(output, restart)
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


def visualize_input(config_file):
    """Make the figure of the input while we tag, with the settings of a config file."""
    config = Config.from_yaml(config_file)
    files = f"{config.preprocessed_data_folder}/{io.FILE}"
    start, end = config.tagging_start_date, config.tagging_end_date

    logger.info(f"Showing the input during the tagging period, from {start} to {end}.")

    # Read one day at a time, to save memory
    averages = []
    for day in cut_period(start, end, "1D"):
        wam_input = io.read_input(files, *day, config.tracking_domain, start.calendar)
        averages.append(visualization.average_input(wam_input))
    average = visualization.combine_averages(averages)

    region = io.load_region(config.tagging_region, average)
    region = io.region_in_period(region, start, end)
    figure, _ = visualization.plot_average_input(average, region)
    save_figure(figure, Path(config.output_folder) / "figures" / "input_event.png")


def visualize_output(config_file):
    """Make the figure of the output, with the settings of a config file."""
    config = Config.from_yaml(config_file)
    files = io.list_output(
        config.output_folder,
        config.tracking_direction,
        config.tracking_start_date,
        config.tracking_end_date,
        config.output_frequency,
    )
    output = tracking.combine([io.read_output(file) for file in files])

    # Where the tagging region was while we tagged, if it moves
    region = io.region_in_period(
        io.load_region(config.tagging_region, output),
        config.tagging_start_date,
        config.tagging_end_date,
    )
    figure, _ = visualization.plot_output(output, region)
    file = Path(config.output_folder) / "figures" / "cumulative_sources.png"
    save_figure(figure, file)


def generate_report(config_file):
    """Make a web page about the output, with the settings of a config file."""
    config = Config.from_yaml(config_file)
    files = io.list_output(
        config.output_folder,
        config.tracking_direction,
        config.tracking_start_date,
        config.tracking_end_date,
        config.output_frequency,
    )
    if pd.Timedelta(config.output_frequency) > pd.Timedelta("6h"):
        logger.info(
            "Each output file is one frame of the animation. For a smoother one, track again "
            "with a shorter output_frequency, such as 3h"
        )

    # Where the tagging region was while we tagged, if it moves
    region = io.region_in_period(
        io.load_region(config.tagging_region, io.read_output(files[0])),
        config.tagging_start_date,
        config.tagging_end_date,
    )
    # Read one file at a time, to save memory
    outputs = (io.read_output(file) for file in files)
    create_report(outputs, Path(config.output_folder) / "report.html", region)


def save_figure(figure, file):
    """Write a figure to a file, and tell where it is."""
    file.parent.mkdir(exist_ok=True, parents=True)
    figure.savefig(file, dpi=200, bbox_inches="tight")
    logger.info(f"Wrote {file}")
