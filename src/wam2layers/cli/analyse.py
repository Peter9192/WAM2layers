"""wam2layers visualize and animate: figures and movies of a run."""

import logging

import click

from wam2layers.analyse import visualization
from wam2layers.cli.logs import copy_config, setup_logging
from wam2layers.config import Config

logger = logging.getLogger(__name__)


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
    log_path = Config.from_yaml(config_file).output_data
    setup_logging(log_path, ctx.obj["debug"])
    copy_config(config_file, log_path)
    logger.info("Welcome to WAM2layers.")
    logger.info("Starting visualizing input data.")
    visualization.visualize_input_data(config_file)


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
    log_path = Config.from_yaml(config_file).output_data
    setup_logging(log_path, ctx.obj["debug"])
    copy_config(config_file, log_path)
    logger.info("Welcome to WAM2layers.")
    logger.info("Starting visualizing output data.")
    visualization.visualize_output_data(config_file)


@visualize_cli.command()
@click.pass_context
@click.argument("config_file", type=click.Path(exists=True))
def both(ctx, config_file):
    """Visualize both input and output data for experiment."""
    log_path = Config.from_yaml(config_file).output_data
    setup_logging(log_path, ctx.obj["debug"])
    copy_config(config_file, log_path)
    logger.info("Welcome to WAM2layers.")
    logger.info("Starting visualizing both input and output data.")
    visualization.visualize_both(config_file)


@click.command()
@click.pass_context
@click.argument("config_file", type=click.Path(exists=True))
@click.option("--every", default="1h", help="Time between the frames (default: 1h)")
@click.option("--output", default=None, help="Where to save it (default: movie.gif)")
def animate(ctx, config_file, every, output):
    """Make a movie of the tracked moisture in the atmosphere.

    This runs the tracking, but writes no output files. A file name that ends in .gif
    needs nothing else; other formats, such as .mp4, need ffmpeg.

    CONFIG_FILE: Path to WAM2layers experiment configuration file.

    Usage examples:

        \b
        - wam2layers animate path/to/cases/era5_2021.yaml
        - wam2layers animate config.yaml --every 3h --output movie.mp4
    """
    from wam2layers.analyse.animation import animate

    config = Config.from_yaml(config_file)
    setup_logging(config.output_data, ctx.obj["debug"])
    logger.info("Welcome to WAM2layers.")
    animate(config, output or config.output_data / "movie.gif", every)
