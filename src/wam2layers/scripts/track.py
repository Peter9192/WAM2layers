"""Track water through the atmosphere, from files to files: `wam2layers track`."""

import json
import logging
from math import ceil
from pathlib import Path
from typing import Annotated, Literal

from cyclopts import Parameter

from wam2layers import io, tracking
from wam2layers.checks import check_tracking_input
from wam2layers.utils.calendar import as_cftime, cut_period
from wam2layers.utils.grid import Box, is_global
from wam2layers.utils.memory import log_peak_memory

logger = logging.getLogger(__name__)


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
    # Older versions called it kvf
    mixing_factor: Annotated[float, Parameter(alias="--kvf")],
    output_frequency: str,
    tracking_domain: Box | None = None,
    periodic_boundary: bool | None = None,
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
            netCDF file with 1 inside the region and 0 outside, or a shapefile, in which all
            shapes together are the region. With values in between, a netCDF file can include part
            of a grid cell. If it has a time dimension, the region moves.
        tagging_start_date: Only follow rain or evaporation from this time.
        tagging_end_date: Only follow rain or evaporation until this time.
        timestep: In seconds. It becomes shorter if it doesn't fit in the interval of the input.
        mixing_factor: Extra exchange between the two layers, as a factor of the net exchange.
        output_frequency: Period of each output file, such as 1D or 6h.
        tracking_domain: Only track in this box. By default, it is the whole input.
        periodic_boundary: Whether the first and last column are neighbours. By default, they are if
            the longitudes of the input go all around the world.
        restart: Continue from the output of an earlier run.
    """
    settings = dict(locals())  # all of the above, to write in the output
    logger.info(f"Output will be written to {output_folder}.")

    # Look at the first day of the input, for the grid and the times
    files = f"{preprocessed_data_folder}/{io.FILE}"
    first_day = io.open_input(files, tracking_start_date)
    grid = io.select_domain(first_day, tracking_domain)
    log_about_input(first_day, timestep)

    # Files can have different calendars, so all days follow the first
    calendar = first_day.time.dt.calendar
    start = as_cftime(tracking_start_date, calendar)
    end = as_cftime(tracking_end_date, calendar)

    # Whether the first and last column are neighbours
    around_the_world = is_global(grid.longitude.values)
    if periodic_boundary is None:
        periodic_boundary = settings["periodic_boundary"] = around_the_world
    elif periodic_boundary != around_the_world:
        logger.warning(
            f"periodic_boundary is {periodic_boundary}, but the longitudes of the input "
            f"{'go' if around_the_world else 'do not go'} all around the world. We use your "
            "setting. Without it, we follow the data"
        )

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
    output, since_start, warned_about = earlier_run, None, set()
    for period in cut_period(start, end, output_frequency)[::order]:
        # Track one day at a time, to save memory. Each continues from the output of the last
        outputs = []
        for day in cut_period(*period, "1D")[::order]:
            wam_input = io.read_input(files, *day, tracking_domain, calendar)
            for problem in check_tracking_input(wam_input):
                name = problem.split()[0]
                if name not in warned_about:  # otherwise it can come back every day
                    warned_about.add(name)
                    logger.warning(f"Check your input. On {day[0]:%Y-%m-%d}, {problem}")
            tags = tracking.create_tags(
                region, wam_input, tagging_start_date, tagging_end_date
            )
            output = tracking.track(
                wam_input,
                rain=tags if backward else None,
                evaporation=None if backward else tags,
                previous=output,
                timestep=timestep,
                mixing_factor=mixing_factor,
                periodic=periodic_boundary,
            )
            outputs.append(output)

        # Write the total of these days
        total = tracking.combine(outputs)
        total.attrs["WAM2Layers_config"] = json.dumps(settings, default=str)
        io.write_output(total, output_folder)
        log_peak_memory()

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
