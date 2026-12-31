"""The command line of WAM2layers.

    wam2layers preprocess era5 config.yaml
    wam2layers track config.yaml --timestep 300

Each command is a function in one of the `scripts`. The arguments of that function are the options
of the command, and its docstring is the help. The package cyclopts takes care of that.
"""

import inspect
import logging
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

import yaml
from cyclopts import App, Parameter
from cyclopts.config import Dict

from wam2layers import __version__
from wam2layers.download import download_from_doi
from wam2layers.download_preprocessed import download_from_config
from wam2layers.example_cases import AVAILABLE_CASES
from wam2layers.scripts.preprocess.arco_era5 import preprocess_arco_era5
from wam2layers.scripts.preprocess.cmip6 import preprocess_cmip
from wam2layers.scripts.preprocess.era5 import preprocess_era5
from wam2layers.scripts.report import generate_report
from wam2layers.scripts.track import run_experiment
from wam2layers.scripts.visualize import (
    visualize_both,
    visualize_input,
    visualize_output,
)
from wam2layers.utils.calendar import fix_deprecated_frequency

logger = logging.getLogger(__name__)

app = App(
    name="wam2layers",
    version=f"wam2layers {__version__} from {Path(__file__).parent} "
    f"(python {sys.version_info.major}.{sys.version_info.minor})",
    help="Follow water through the atmosphere, in two layers.",
    help_epilogue="The options can also be in a config file. Those on the command line go first, "
    "so this changes one setting: wam2layers track config.yaml --timestep 300",
    # So that you can write --levels 500 700 instead of --levels 500 --levels 700
    default_parameter=Parameter(consume_multiple=True, negative_iterable=()),
)

preprocess = App(name="preprocess", help="Prepare data for the tracking.")
preprocess.command(preprocess_era5, name="era5")
preprocess.command(preprocess_arco_era5, name="arco-era5")
preprocess.command(preprocess_cmip, name="cmip")
app.command(preprocess)

app.command(run_experiment, name="track")

figure = App(name="figure", help="Make a figure of the input or the output.")
figure.command(visualize_input, name="input")
figure.command(visualize_output, name="output")
app.command(figure)

app.command(generate_report, name="report")

# The names of the figures in older versions. They still work, but --help doesn't show them
visualize = App(name="visualize", show=False)
visualize.command(visualize_input, name="input")
visualize.command(visualize_output, name="output")
visualize.command(visualize_both, name="both")
app.command(visualize)

app.command(download_from_config)


@app.command
def download(case: Literal[tuple(AVAILABLE_CASES)]):
    """Download the input data of an example.

    Args:
        case: Name of the example.
    """
    download_from_doi(AVAILABLE_CASES[case], name=case)


@app.meta.default
def launch(
    *words: Annotated[str, Parameter(show=False, allow_leading_hyphen=True)],
    debug: Annotated[bool, Parameter(negative="")] = False,
):
    """Read the config file, start the log, and run a command.

    Args:
        words: everything on the command line after wam2layers, such as track config.yaml
        debug: Show all messages in the terminal. They are always in the log file.
    """
    config_files = [word for word in words if word.endswith((".yaml", ".yml"))]
    options = [word for word in words if word not in config_files]
    # A config file has the settings of all commands, so ignore those of the others
    app.config = [
        Dict(
            read_config(file),
            source=file,
            allow_unknown=True,
            use_commands_as_keys=False,
        )
        for file in config_files
    ]
    command, settings, _ = app.parse_args(options)
    settings.apply_defaults()

    # The log goes to the folder with the results, next to a copy of the config file
    used = settings.arguments
    folder = used.get("output_folder", used.get("preprocessed_data_folder"))
    if folder:
        setup_logging(folder, debug)
        for file in config_files:
            shutil.copy(file, folder)
        logger.info("Welcome to WAM2layers.")
        logger.info(f"Starting: wam2layers {' '.join(words)}")
        logger.debug(f"With these settings: {used}")
    else:
        logging.basicConfig(level=logging.INFO)
    for file in config_files:
        for name in read_config(file).keys() - list_settings(app):
            logger.warning(
                f"Ignored {name} in {file}, because there is no setting with this name. Check "
                "the spelling, or if it was removed: "
                "https://github.com/WAM2layers/WAM2layers/blob/main/CHANGELOG.md"
            )
    command(*settings.args, **settings.kwargs)


def read_config(file: str) -> dict:
    """Return the settings in a config file, with ~ replaced by the home folder."""
    settings = yaml.safe_load(Path(file).read_text())
    for name, value in settings.items():
        if str(value).startswith("~"):
            settings[name] = str(Path(value).expanduser())
        if name.endswith("_frequency"):  # older files can have 1H instead of 1h
            settings[name] = fix_deprecated_frequency(str(value))
    return settings


def list_settings(commands: App) -> set[str]:
    """Return the names of the settings of all commands."""
    names = set()
    for command in commands.subapps:
        if command.default_command:
            names |= inspect.signature(command.default_command).parameters.keys()
        else:  # a group, such as visualize
            names |= list_settings(command)
    return names


def setup_logging(log_path: str | Path, debug: bool):
    """Configure logging behaviour.

    Messages with logging.INFO (and higher) are written to stdout
    Messages with logging.DEBUG (and higher) are written to wam2layers.log

    Args:
        log_path: Folder in which the logging file should be created.
        debug: If DEBUG level messages should also be printed to the terminal.
    """
    Path(log_path).mkdir(exist_ok=True, parents=True)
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
