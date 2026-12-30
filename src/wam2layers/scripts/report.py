"""Make a web page about the results: `wam2layers generate report`."""

import logging
from pathlib import Path
from typing import Literal

import pandas as pd

from wam2layers import io
from wam2layers.analysis.report import create_report
from wam2layers.io import Box
from wam2layers.utils.calendar import CALENDAR_TYPES, as_cftime

logger = logging.getLogger(__name__)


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
