"""Complete workflows: from files, through all steps, to files again.

These functions show how to combine the functions in the rest of the package. The command line
in `cli.py` only calls them.
"""

import json
import logging
from math import ceil
from pathlib import Path
from typing import Literal

import pandas as pd

from wam2layers import io, tracking
from wam2layers.analysis import visualization
from wam2layers.analysis.report import create_report
from wam2layers.config import Config
from wam2layers.preprocessing import run_in_parallel
from wam2layers.scripts import arco_era5, era5_model_levels
from wam2layers.utils.calendar import CALENDAR_TYPES, as_cftime, cut_period

logger = logging.getLogger(__name__)

Box = tuple[float, float, float, float]  # west, south, east, north [degrees]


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


def run_experiment(
    *,
    preprocessed_data_folder: str,
    output_folder: Path,
    tracking_direction: Literal["forward", "backward"],
    tracking_start_date: str,
    tracking_end_date: str,
    tagging_region: Box | Path,
    tagging_start_date: str,
    tagging_end_date: str,
    timestep: int,
    kvf: float,
    periodic_boundary: bool,
    output_frequency: str,
    tracking_domain: Box | None = None,
    restart: bool = False,
):
    """Track where rain came from, or where evaporated water rains out.

    Dates are written as 2021-07-01 or 2021-07-01T12:00. A box is west, south, east and north, in
    degrees. If west is larger than east, it crosses the antimeridian.

    Args:
        preprocessed_data_folder: Folder or URL (OPeNDAP) with the preprocessed input.
        output_folder: Folder for the results. It is created if it doesn't exist.
        tracking_direction: Backward follows rain back to where it evaporated. Forward follows
            evaporation to where it rains out.
        tracking_start_date: Start of the tracking, also if you track backward.
        tracking_end_date: End of the tracking, later than the start.
        tagging_region: Which rain (backward) or evaporation (forward) to follow. A box, or a
            netCDF file with 1 inside the region and 0 outside, or a shapefile.
        tagging_start_date: Only follow rain or evaporation from this time.
        tagging_end_date: Only follow rain or evaporation until this time.
        timestep: In seconds. It becomes shorter if it doesn't fit in the interval of the input.
        kvf: Extra exchange between the two layers, as a factor of the net exchange.
        periodic_boundary: Whether the first and last column are neighbours, for global data.
        output_frequency: Period of each output file, such as 1D or 6h.
        tracking_domain: Only track in this box. By default, it is the whole input.
        restart: Continue from the output of an earlier run.
    """
    settings = dict(locals())  # all of the above, to write in the output
    logger.info(f"Output will be written to {output_folder}.")
    if tracking_domain and periodic_boundary:
        logger.warning(
            "Periodic boundary set to true while using a subdomain. Are you sure?"
        )

    # Look at the first day of the input, for the grid and the times
    files = f"{preprocessed_data_folder}/{io.FILE}"
    first_day = io.open_input(files, tracking_start_date)
    grid = io.select_domain(first_day, tracking_domain)
    log_about_input(first_day, timestep)

    # Files can have different calendars, so all days follow the first
    calendar = first_day.time.dt.calendar
    start = as_cftime(tracking_start_date, calendar)
    end = as_cftime(tracking_end_date, calendar)

    # Load the tagging region
    region = io.load_region(tagging_region, grid)
    if str(tagging_region).endswith(".shp"):
        # So that you can check what we made of it
        debug = Path(output_folder) / "debug"
        debug.mkdir(exist_ok=True, parents=True)
        region.to_netcdf(debug / "tagging_region.nc")

    # Start without tracked water in the atmosphere, or with that of an earlier run
    backward = tracking_direction == "backward"
    earlier_run = None
    if restart:
        began = end if backward else start
        earlier_run = io.read_output(
            io.output_path(output_folder, tracking_direction, began)
        )

    # Go through the periods of the output files. Backward, the last one comes first
    order = -1 if backward else 1
    output, since_start = earlier_run, None
    for period in cut_period(start, end, output_frequency)[::order]:
        # Track one day at a time, to save memory. Each continues from the output of the last
        outputs = []
        for day in cut_period(*period, "1D")[::order]:
            wam_input = io.read_input(files, *day, tracking_domain, calendar)
            tags = tracking.create_tags(
                region, wam_input, tagging_start_date, tagging_end_date
            )
            output = tracking.track(
                wam_input,
                rain=tags if backward else None,
                evaporation=None if backward else tags,
                previous=output,
                timestep=timestep,
                mixing=kvf,
                periodic=periodic_boundary,
            )
            outputs.append(output)

        # Write the total of these days
        total = tracking.combine(outputs)
        total.attrs["WAM2Layers_config"] = json.dumps(settings, default=str)
        io.write_output(total, output_folder)

        # Show where the tagged water is now
        since_start = tracking.combine([since_start, total]) if since_start else total
        log_progress(since_start, earlier_run)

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


def visualize_input(
    *,
    preprocessed_data_folder: str,
    output_folder: Path,
    tagging_region: Box | Path,
    tagging_start_date: str,
    tagging_end_date: str,
    tracking_domain: Box | None = None,
):
    """Make maps of the input: rain, evaporation, water and transport while we tag.

    Args:
        preprocessed_data_folder: Folder or URL (OPeNDAP) with the preprocessed input.
        output_folder: The figure goes to the folder figures in here.
        tagging_region: Draw the outline of this box, netCDF file or shapefile.
        tagging_start_date: Start of the period to show.
        tagging_end_date: End of the period to show.
        tracking_domain: Only show this box. By default, it is the whole input.
    """
    files = f"{preprocessed_data_folder}/{io.FILE}"
    calendar = io.open_input(files, tagging_start_date).time.dt.calendar
    start = as_cftime(tagging_start_date, calendar)
    end = as_cftime(tagging_end_date, calendar)
    logger.info(f"Showing the input during the tagging period, from {start} to {end}.")

    # Read one day at a time, to save memory
    averages = []
    for day in cut_period(start, end, "1D"):
        wam_input = io.read_input(files, *day, tracking_domain, calendar)
        averages.append(visualization.average_input(wam_input))
    average = visualization.combine_averages(averages)

    region = io.load_region(tagging_region, average)
    region = io.region_in_period(region, start, end)
    figure, _ = visualization.plot_average_input(average, region)
    save_figure(figure, Path(output_folder) / "figures" / "input_event.png")


def visualize_output(
    *,
    output_folder: Path,
    tracking_direction: Literal["forward", "backward"],
    tracking_start_date: str,
    tracking_end_date: str,
    output_frequency: str,
    tagging_region: Box | Path,
    tagging_start_date: str,
    tagging_end_date: str,
    calendar: CALENDAR_TYPES = "standard",
):
    """Make a map of where the tagged rain evaporated, or where the evaporation rained out.

    Use the same settings as for the tracking, to find its output files.

    Args:
        output_folder: Folder with the output of the tracking. The figure goes to the folder
            figures in here.
        tracking_direction: Direction of the tracking.
        tracking_start_date: Start of the tracking.
        tracking_end_date: End of the tracking.
        output_frequency: Period of each output file, such as 1D or 6h.
        tagging_region: Draw the outline of this box, netCDF file or shapefile.
        tagging_start_date: Start of the tagging, for a region that moves.
        tagging_end_date: End of the tagging, for a region that moves.
        calendar: Calendar of the output.
    """
    start = as_cftime(tracking_start_date, calendar)
    end = as_cftime(tracking_end_date, calendar)
    files = io.list_output(
        output_folder, tracking_direction, start, end, output_frequency
    )
    output = tracking.combine([io.read_output(file) for file in files])

    # Where the tagging region was while we tagged, if it moves
    region = io.region_in_period(
        io.load_region(tagging_region, output),
        as_cftime(tagging_start_date, calendar),
        as_cftime(tagging_end_date, calendar),
    )
    figure, _ = visualization.plot_output(output, region)
    file = Path(output_folder) / "figures" / "cumulative_sources.png"
    save_figure(figure, file)


def visualize_both(
    *,
    preprocessed_data_folder: str,
    output_folder: Path,
    tracking_direction: Literal["forward", "backward"],
    tracking_start_date: str,
    tracking_end_date: str,
    output_frequency: str,
    tagging_region: Box | Path,
    tagging_start_date: str,
    tagging_end_date: str,
    tracking_domain: Box | None = None,
    calendar: CALENDAR_TYPES = "standard",
):
    """Make the figures of the input and the output. See the help of those commands."""
    tagging = {
        "tagging_region": tagging_region,
        "tagging_start_date": tagging_start_date,
        "tagging_end_date": tagging_end_date,
    }
    visualize_input(
        preprocessed_data_folder=preprocessed_data_folder,
        output_folder=output_folder,
        tracking_domain=tracking_domain,
        **tagging,
    )
    visualize_output(
        output_folder=output_folder,
        tracking_direction=tracking_direction,
        tracking_start_date=tracking_start_date,
        tracking_end_date=tracking_end_date,
        output_frequency=output_frequency,
        calendar=calendar,
        **tagging,
    )


def generate_report(
    *,
    output_folder: Path,
    tracking_direction: Literal["forward", "backward"],
    tracking_start_date: str,
    tracking_end_date: str,
    output_frequency: str,
    tagging_region: Box | Path,
    tagging_start_date: str,
    tagging_end_date: str,
    calendar: CALENDAR_TYPES = "standard",
):
    """Make a web page with an animation of the tagged water, and all settings.

    Use the same settings as for the tracking, to find its output files.

    Args:
        output_folder: Folder with the output of the tracking. The report goes here too.
        tracking_direction: Direction of the tracking.
        tracking_start_date: Start of the tracking.
        tracking_end_date: End of the tracking.
        output_frequency: Period of each output file, such as 1D or 6h. Each file is one frame of
            the animation.
        tagging_region: Draw the outline of this box, netCDF file or shapefile.
        tagging_start_date: Start of the tagging, for a region that moves.
        tagging_end_date: End of the tagging, for a region that moves.
        calendar: Calendar of the output.
    """
    start = as_cftime(tracking_start_date, calendar)
    end = as_cftime(tracking_end_date, calendar)
    files = io.list_output(
        output_folder, tracking_direction, start, end, output_frequency
    )
    if pd.Timedelta(output_frequency) > pd.Timedelta("6h"):
        logger.info(
            "Each output file is one frame of the animation. For a smoother one, track again "
            "with a shorter output_frequency, such as 3h"
        )

    # Where the tagging region was while we tagged, if it moves
    region = io.region_in_period(
        io.load_region(tagging_region, io.read_output(files[0])),
        as_cftime(tagging_start_date, calendar),
        as_cftime(tagging_end_date, calendar),
    )
    # Read one file at a time, to save memory
    outputs = (io.read_output(file) for file in files)
    create_report(outputs, Path(output_folder) / "report.html", region)


def save_figure(figure, file):
    """Write a figure to a file, and tell where it is."""
    file.parent.mkdir(exist_ok=True, parents=True)
    figure.savefig(file, dpi=200, bbox_inches="tight")
    logger.info(f"Wrote {file}")
