"""Make a web page about the results: `wam2layers generate report`."""

import logging
from datetime import timedelta
from pathlib import Path

from wam2layers import io
from wam2layers.analysis.report import create_report

logger = logging.getLogger(__name__)


def generate_report(output_folder: Path, *, files: str = "*track_*.nc"):
    """Make a web page with an animation of the tagged water, and all settings.

    Args:
        output_folder: Folder with the output of the tracking. The report goes here too. Each
            output file is one frame of the animation.
        files: Only use files with a name like this, if there are more runs in the folder.
    """
    paths = io.list_output(output_folder, files)
    first = io.read_output(paths[0])
    if first.end.item() - first.start.item() > timedelta(hours=6):
        logger.info(
            "Each output file is one frame of the animation. For a smoother one, track again "
            "with a shorter output_frequency, such as 3h"
        )
    # Read one file at a time, to save memory
    outputs = (io.read_output(path) for path in paths)
    region = io.load_region_of_output(first)
    create_report(outputs, Path(output_folder) / "report.html", region)
