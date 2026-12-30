"""Command-line interface for the WAM2layers model.

This module contains all the functionality that makes it possible to run wam2layers on the command line, like so:

    wam2layers preprocess era5 floodcase.yaml
    wam2layers track floodcase.yaml

et cetera. It is built with [click](https://click.palletsprojects.com/en/8.1.x/).
"""

import logging
import shutil
import sys
from datetime import datetime
from math import ceil
from pathlib import Path
from typing import Union

import click
import pandas as pd

from wam2layers import __version__, io, tracking
from wam2layers.analysis import visualization
from wam2layers.analysis.report import create_report
from wam2layers.config import Config
from wam2layers.download import download_from_doi
from wam2layers.download_preprocessed import download_from_config as download_bakels25
from wam2layers.example_cases import AVAILABLE_CASES
from wam2layers.preprocessing import run_in_parallel
from wam2layers.scripts import (
    arco_era5,
    cmip6,
    era5_model_levels,
    era5_pressure_levels,
)
from wam2layers.utils.calendar import as_cftime, cut_period, validate_calendar_type

logger = logging.getLogger(__name__)


def setup_logging(log_path: Union[str, Path], debug: bool):
    """Configure logging behaviour.

    Messages with logging.INFO (and higher) are written to stdout
    Messages with logging.DEBUG (and higher) are written to wam2layers.log

    Args:
        log_path: Folder in which the logging file should be created.
        debug: If DEBUG level messages should also be printed to the terminal.
    """
    # https://stackoverflow.com/a/58828499
    # With microseconds, because a short run can start in the same second as the last one
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")

    file_handler = logging.FileHandler(
        Path(log_path, f"wam2layers_{timestamp}.log"), mode="w"
    )
    stream_handler = logging.StreamHandler()

    if debug:
        stream_handler.setLevel(logging.DEBUG)
    else:
        stream_handler.setLevel(logging.INFO)

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(message)s",
        handlers=[file_handler, stream_handler],
    )


def _copy_config_yaml(yaml_path, target_path):
    """Copy config file to the output path."""
    shutil.copy(yaml_path, target_path)


def get_wam_version():
    """Get the version of WAM2layers"""
    pkg_dir = Path(__file__).parent.absolute()
    return (
        f"wam2layers {__version__} from {pkg_dir} "
        f"(python {sys.version_info.major}.{sys.version_info.minor})"
    )


@click.group()
@click.pass_context
@click.version_option(message=get_wam_version())
@click.option("--debug", is_flag=True, help="Print debug statements to terminal.")
def cli(ctx, debug):
    """Command line interface to WAM2layers."""
    ctx.obj = dict()
    ctx.obj["debug"] = debug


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


# Command line setup for tracking
@cli.command()
@click.pass_context
@click.argument("config_file", type=click.Path(exists=True))
def track(ctx, config_file):
    """Run WAM2layers tracking experiment.

    CONFIG_FILE: Path to WAM2layers experiment configuration file.

    Usage examples:

        \b
        - wam2layers track path/to/cases/era5_2021.yaml
    """
    config = Config.from_yaml(config_file)
    log_path = config.output_folder
    setup_logging(log_path, ctx.obj["debug"])
    _copy_config_yaml(config_file, log_path)
    logger.info("Welcome to WAM2layers.")
    logger.info(f"Starting {config.tracking_direction} tracking experiment.")
    run_experiment(config_file)


@cli.command(hidden=True)
def backtrack():
    msg = (
        "The `backtrack` and `forwardtrack` commands have been removed in favor of "
        "`track`.\nPlease specify the tracking direction in your config file and use "
        "the `track` command instead."
        "\n"
        "\nFor example, in your config.yaml file add:"
        "\n    # Tracking"
        "\n    tracking_direction: backward"
    )
    raise ValueError(msg)


@cli.command(hidden=True)
def forwardtrack():
    msg = (
        "The `backtrack` and `forwardtrack` commands have been removed in favor of "
        "`track`.\nPlease specify the tracking direction in your config file and use "
        "the `track` command instead."
        "\n"
        "\nFor example, in your config.yaml file add:"
        "\n    # Tracking"
        "\n    tracking_direction: forward"
    )
    raise ValueError(msg)


# Command line setup for preprocess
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


@click.group()
def preproc_cli():
    """Pre-process raw input data for tracking with WAM2layers"""
    pass


@preproc_cli.command()
@click.pass_context
@click.argument("config_file", type=click.Path(exists=True))
def era5(ctx, config_file):
    """Preprocess ERA5 data for WAM2layers tracking experiments.

    CONFIG_FILE: Path to WAM2layers experiment configuration file.

    Usage examples:

        \b
        - wam2layers preprocess era5 path/to/cases/era5_2021.yaml
    """
    log_path = Config.from_yaml(config_file).preprocessed_data_folder
    setup_logging(log_path, ctx.obj["debug"])
    _copy_config_yaml(config_file, log_path)
    logger.info("Welcome to WAM2layers.")
    logger.info("Starting preprocessing ERA5 data.")
    on_model_levels = Config.from_yaml(config_file).level_type == "model_levels"
    script = era5_model_levels if on_model_levels else era5_pressure_levels
    prep_experiment(config_file, script)


@preproc_cli.command()
@click.pass_context
@click.argument("config_file", type=click.Path(exists=True))
def cmip(ctx, config_file):
    """Preprocess CMIP data for WAM2layers tracking experiments.

    CONFIG_FILE: Path to WAM2layers experiment configuration file.

    Note that currently only the right variables from the right MIPs are supported:
        MIP table "3hr":
            hfls,
            pr
        MIP table "6hrPlevPt":
            hus,
            huss,
            ua,
            uas,
            va,
            vas
        MIP table "6hrLev":
            ps

    Usage examples:

        \b
        - wam2layers preprocess cmip path/to/cases/cmip_2021.yaml
    """
    log_path = Config.from_yaml(config_file).preprocessed_data_folder
    setup_logging(log_path, ctx.obj["debug"])
    _copy_config_yaml(config_file, log_path)
    logger.info("Welcome to WAM2layers.")
    logger.info("Starting preprocessing CMIP data.")
    validate_calendar_type(Config.from_yaml(config_file))
    prep_experiment(config_file, cmip6)


@preproc_cli.command(name="arco-era5")
@click.pass_context
@click.argument("config_file", type=click.Path(exists=True))
def arco(ctx, config_file):
    """Preprocess ARCO-ERA5 data for WAM2layers tracking experiments.

    CONFIG_FILE: Path to WAM2layers experiment configuration file.

    Usage examples:

        \b
        - wam2layers preprocess arco-era5 path/to/cases/era5_2021.yaml
    """
    log_path = Config.from_yaml(config_file).preprocessed_data_folder
    setup_logging(log_path, ctx.obj["debug"])
    _copy_config_yaml(config_file, log_path)
    logger.info("Welcome to WAM2layers.")
    logger.info("Starting preprocessing ARCO-ERA5 data.")
    if Config.from_yaml(config_file).calendar != "proleptic_gregorian":
        raise ValueError("For ARCO-ERA5, calendar should be proleptic_gregorian")
    prep_experiment(config_file, arco_era5)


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


# Command line setup for visualization
@click.group()
def visualize_cli():
    """Visualize input or output data of a WAM2layers experiment"""


@visualize_cli.command()
@click.pass_context
@click.argument("config_file", type=click.Path(exists=True))
def input(ctx, config_file):
    """Visualize input data for experiment.

    CONFIG_FILE: Path to WAM2layers experiment configuration file.

    Usage examples:

        \b
        - wam2layers visualize input path/to/cases/era5_2021.yaml
    """
    log_path = Config.from_yaml(config_file).output_folder
    setup_logging(log_path, ctx.obj["debug"])
    _copy_config_yaml(config_file, log_path)
    logger.info("Welcome to WAM2layers.")
    logger.info("Starting visualizing input data.")
    visualize_input(config_file)


@visualize_cli.command()
@click.pass_context
@click.argument("config_file", type=click.Path(exists=True))
def output(ctx, config_file):
    """Visualize output data for experiment.

    CONFIG_FILE: Path to WAM2layers experiment configuration file.

    Usage examples:

        \b
        - wam2layers visualize output path/to/cases/era5_2021.yaml
    """
    log_path = Config.from_yaml(config_file).output_folder
    setup_logging(log_path, ctx.obj["debug"])
    _copy_config_yaml(config_file, log_path)
    logger.info("Welcome to WAM2layers.")
    logger.info("Starting visualizing output data.")
    visualize_output(config_file)


@visualize_cli.command()
@click.pass_context
@click.argument("config_file", type=click.Path(exists=True))
def both(ctx, config_file):
    """Visualize both input and output data for experiment."""
    log_path = Config.from_yaml(config_file).output_folder
    setup_logging(log_path, ctx.obj["debug"])
    _copy_config_yaml(config_file, log_path)
    logger.info("Welcome to WAM2layers.")
    logger.info("Starting visualizing both input and output data.")
    visualize_input(config_file)
    visualize_output(config_file)


# Command line setup for everything that we write for others to read
@click.group()
def generate_cli():
    """Generate a report of a WAM2layers experiment"""


@generate_cli.command()
@click.pass_context
@click.argument("config_file", type=click.Path(exists=True))
def report(ctx, config_file):
    """Make a web page with an animation of the tagged water, and all settings.

    CONFIG_FILE: Path to WAM2layers experiment configuration file.

    Usage examples:

        \b
        - wam2layers generate report path/to/cases/era5_2021.yaml
    """
    log_path = Config.from_yaml(config_file).output_folder
    setup_logging(log_path, ctx.obj["debug"])
    _copy_config_yaml(config_file, log_path)
    logger.info("Welcome to WAM2layers.")
    logger.info("Starting to make a report.")
    generate_report(config_file)


cli.add_command(preproc_cli, name="preprocess")
cli.add_command(visualize_cli, name="visualize")
cli.add_command(generate_cli, name="generate")


# Command line setup for downloading input data
@cli.command()
@click.pass_context
@click.argument("case", type=click.Choice(AVAILABLE_CASES.keys()))
def download(ctx, case):
    """Download input data for named (example) cases."""
    logging.basicConfig(level=logging.INFO)
    doi = AVAILABLE_CASES.get(case, None)

    if doi is None:
        raise ValueError(
            f"Cannot download input data for {case}. Choose from {AVAILABLE_CASES.keys()}"
        )

    download_from_doi(doi, name=case)


@cli.command()
@click.pass_context
@click.argument("config_file", type=click.Path(exists=True))
@click.option(
    "--protocol",
    type=click.Choice(["http", "dap4"]),
    default="http",
    help="""http is simpler but downloads full file;
            dap4 can subselect on the server but is less stable (default: http)""",
)
@click.option(
    "--crop/--no-crop",
    default=True,
    help="""Whether to crop the domain or keep the global extent.
            If crop is true and protocol is http, cropping happens after download;
            with dap4 it happens on the server (default: crop)""",
)
def download_from_config(ctx, config_file, protocol, crop):
    """Download input data WAM2layers based on config file.

    Downloads input data from Bakels '25 based on the provided wam2layers configuration file.
    """
    logging.basicConfig(level=logging.INFO)
    download_bakels25(config_file, protocol, crop)


if __name__ == "__main__":
    # To debug the program, invoke with `python -m wam2layers.cli track config.yaml`
    import ipdb

    try:
        cli()  # or whatever function your CLI runs
    except Exception:
        ipdb.post_mortem()
