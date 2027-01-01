"""Make figures of the input and the output: `wam2layers visualize`."""

import logging
from pathlib import Path

from wam2layers import io, tracking
from wam2layers.analysis import visualization
from wam2layers.utils.calendar import as_cftime, cut_period
from wam2layers.utils.grid import Box

logger = logging.getLogger(__name__)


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


def visualize_output(output_folder: Path, *, files: str = "*track_*.nc"):
    """Make a map of where the tagged rain evaporated, or where the evaporation rained out.

    Args:
        output_folder: Folder with the output of the tracking. The figure goes to the folder
            figures in here.
        files: Only use files with a name like this, if there are more runs in the folder.
    """
    paths = io.list_output(output_folder, files)
    output = tracking.combine([io.read_output(path) for path in paths])
    figure, _ = visualization.plot_output(output, io.load_region_of_output(output))
    file = Path(output_folder) / "figures" / "cumulative_sources.png"
    save_figure(figure, file)


def visualize_both(
    *,
    preprocessed_data_folder: str,
    output_folder: Path,
    tagging_region: Box | Path,
    tagging_start_date: str,
    tagging_end_date: str,
    tracking_domain: Box | None = None,
    files: str = "*track_*.nc",
):
    """Make the figures of the input and the output. See the help of those commands."""
    visualize_input(
        preprocessed_data_folder=preprocessed_data_folder,
        output_folder=output_folder,
        tagging_region=tagging_region,
        tagging_start_date=tagging_start_date,
        tagging_end_date=tagging_end_date,
        tracking_domain=tracking_domain,
    )
    visualize_output(output_folder, files=files)


def save_figure(figure, file):
    """Write a figure to a file, and tell where it is."""
    file.parent.mkdir(exist_ok=True, parents=True)
    figure.savefig(file, dpi=200, bbox_inches="tight")
    logger.info(f"Wrote {file}")
