"""Logging for the commands: to the terminal, and to a file next to the data."""

import logging
import shutil
from datetime import datetime
from pathlib import Path

import click


def setup_logging(log_path: str | Path, debug: bool):
    """Configure logging behaviour.

    Messages with logging.INFO (and higher) are written to stdout
    Messages with logging.DEBUG (and higher) are written to a file named after the
    command and the time, e.g. wam2layers_track_20260101-120000.log

    Args:
        log_path: Folder in which the logging file should be created.
        debug: If DEBUG level messages should also be printed to the terminal.
    """
    # https://stackoverflow.com/a/58828499
    Path(log_path).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    command = "_".join(
        ["wam2layers", *click.get_current_context().command_path.split()[1:]]
    )
    file_handler = logging.FileHandler(
        Path(log_path, f"{command}_{timestamp}.log"), mode="w"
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


def copy_config(yaml_path, target_path):
    """Copy config file to the output path."""
    shutil.copy(yaml_path, target_path)
