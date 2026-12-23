"""wam2layers preprocess: from atmosphere data to forcing data, kept in a store."""

import logging

import click

from wam2layers import forcing
from wam2layers.cli.logs import copy_config, setup_logging
from wam2layers.config import Config

logger = logging.getLogger(__name__)


@click.command()
@click.pass_context
@click.argument("config_file", type=click.Path(exists=True))
def preprocess(ctx, config_file):
    """Fill the forcing store of the config, without tracking.

    CONFIG_FILE: Path to WAM2layers experiment configuration file.

    The forcing data is made from the raw data (or copied from another store) for
    each day in the forcing period, and kept in forcing_data.store.

    Usage examples:

        \b
        - wam2layers preprocess path/to/cases/era5_2021.yaml
    """
    config = Config.from_yaml(config_file)
    log_path = config.forcing_data.store or config.output_data  # next to the store
    setup_logging(log_path, ctx.obj["debug"])
    copy_config(config_file, log_path)
    logger.info("Welcome to WAM2layers.")
    logger.info(f"Preprocessing {config.raw_data.dataset} data.")
    forcing.preprocess(config)
