"""Command-line interface for the WAM2layers model.

This module contains all the functionality that makes it possible to run wam2layers on the command line, like so:

    wam2layers preprocess floodcase.yaml
    wam2layers track floodcase.yaml

et cetera. It is built with [click](https://click.palletsprojects.com/en/8.1.x/).
"""

import sys
from pathlib import Path

import click

from wam2layers import __version__
from wam2layers.cli.analyse import animate, visualize_cli
from wam2layers.cli.download import download
from wam2layers.cli.preprocess import preprocess
from wam2layers.cli.track import backtrack, forwardtrack, track


def get_wam_version():
    """Get the version of WAM2layers"""
    pkg_dir = Path(__file__).parent.parent.absolute()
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


for command in [track, backtrack, forwardtrack, preprocess, animate, download]:
    cli.add_command(command)
cli.add_command(visualize_cli, name="visualize")


if __name__ == "__main__":
    # To debug the program, invoke with `python -m wam2layers.cli track config.yaml`
    import ipdb  # noqa: T100

    try:
        cli()  # or whatever function your CLI runs
    except Exception:  # noqa: BLE001
        ipdb.post_mortem()
