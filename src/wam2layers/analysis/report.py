"""A report of the tracking: one web page with an animation, and where the results come from.

The page itself is in `report.html`. It draws the numbers that `create_report` puts in it, and
loads nothing from the internet, so you can send the file to anybody.
"""

import base64
import gzip
import json
import logging
import re
import warnings
from collections.abc import Iterable
from datetime import UTC, datetime
from html import escape
from math import ceil
from pathlib import Path

import numpy as np
import shapely
import xarray as xr

from wam2layers import __version__
from wam2layers.provenance import read_steps
from wam2layers.tracking import combine, get_budget
from wam2layers.utils.grid import get_cell_sizes, is_projected

logger = logging.getLogger(__name__)

PAGE = Path(__file__).parent / "report.html"
MOST_COLUMNS = 400  # of the maps in the page, otherwise the file becomes too large


def create_report(
    outputs: Iterable[xr.Dataset],
    file: str | Path,
    region: xr.DataArray | None = None,
    title: str | None = None,
) -> None:
    """Write a web page with an animation of the tagged water, and where the results come from.

    Arguments:
        outputs: from `track` or `read_output`, in the order of the tracking. Each is a frame of
            the animation, so they should be for a few hours at most. We need only one at a
            time, so for large files you can use `(read_output(file) for file in files)`
        file: name of the page, such as "report.html"
        region: draw the outline of the tagging region. See `load_region`
        title: text above the page
    """
    # TODO: also for grids on a flat map. The page draws all cells in straight rows and columns
    # Each frame has the water in the air, and all that we found up to then
    total, frames, times = None, [], []
    kg = {"found": [], "left": [], "lost": [], "in_air": []}
    for output in outputs:
        if is_projected(output):
            raise ValueError("A report needs a grid with a latitude for each row")
        total = combine([total, output]) if total else output
        backward = total.attrs["direction"] == "backward"
        # Backward, each output ends at its earliest time
        times.append(str((output.start if backward else output.end).values)[:16])
        frames.append(make_coarser(total[["found", "in_atmosphere"]].sum("layer")))

        in_kg = (total.drop_vars("flux_factor") * get_cell_sizes(total)[0]).sum()
        kg["found"].append(in_kg.found.item())
        kg["left"].append(in_kg.left_domain.item())
        kg["lost"].append(in_kg.lost.item())
        kg["in_air"].append(in_kg.in_atmosphere.item())

    maps = xr.concat(frames, "frame")
    origin = describe_origin(total)
    data = {
        "backward": backward,
        "times": times,
        "latitude": maps.latitude.values.round(4).tolist(),
        "longitude": maps.longitude.values.round(4).tolist(),
        "in_air": pack(maps.in_atmosphere.values),
        "found": pack(maps.found.values),
        "tagged": pack(make_coarser(total[["tagged"]]).tagged.values[None]),
        "kg": kg,
        # Below the images, for if you save them
        "source": [
            f"WAM2layers {total.attrs.get('version', '')}, tracking {origin['Tracking']}",
            f"Input: {origin.get('Input', 'unknown')}",
        ],
        "coast": get_coastlines(maps),
        "region": [] if region is None else get_outline(region),
    }
    if title is None:
        title = (
            "Where did the rain come from?" if backward else "Where did it rain out?"
        )
    config = json.loads(total.attrs.get("WAM2Layers_config", "{}"))

    page = PAGE.read_text(encoding="utf-8")
    page = page.replace("<!--TITLE-->", escape(title))
    page = page.replace("<!--BUDGET-->", make_rows(describe_budget(total)))
    page = page.replace("<!--ORIGIN-->", make_rows(origin | describe_credit(total)))
    steps = {
        f"{step}: {name}": value
        for step, settings in read_steps(total).items()
        for name, value in settings.items()
    }
    page = page.replace("<!--CONFIG-->", make_rows(config | steps))
    page = page.replace("<!--DATA-->", json.dumps(data).replace("<", "\\u003c"))
    Path(file).write_text(page, encoding="utf-8")
    logger.info(f"Wrote {file}")


def describe_budget(total: xr.Dataset) -> dict[str, str]:
    """Return where all tagged water went, in words."""
    backward = total.attrs["direction"] == "backward"
    names = {
        "found": "Evaporated on this map" if backward else "Rained out on this map",
        "left_domain": "Came in over the edge of the map"
        if backward
        else "Left over the edge of the map",
        "in_atmosphere": "Still in the air when the tracking ended",
        "lost": "Lost in the model, because it didn't fit in a grid cell",
        "gained": "Gained in the model, to prevent negative amounts",
    }
    budget = get_budget(total)
    rows = {text: f"{budget[name]:.2f}%" for name, text in names.items()}
    limited = float((total.flux_factor < 1).mean())
    rows[
        "Grid cells where we limited the moisture flux, because the timestep was too long"
    ] = f"{limited:.1%}"
    return rows


def describe_origin(total: xr.Dataset) -> dict[str, str]:
    """Return how the output was made: the input, the version and the settings."""
    names = {
        "input": "Input",
        "version": "Version of WAM2layers",
        "timestep": "Timestep, at most [s]",
        "mixing_factor": "Extra mixing between the layers",
        "periodic": "Map goes around the world",
    }
    period = [
        str(time.values)[:16].replace("T", " ") for time in [total.start, total.end]
    ]
    rows = {"Tracking": f"{total.attrs['direction']}, {period[0]} to {period[1]}"}
    # Files of older versions don't have all of them
    rows |= {text: str(total.attrs[k]) for k, text in names.items() if k in total.attrs}
    rows["This page"] = (
        f"made on {datetime.now(UTC):%Y-%m-%d}, with version {__version__}"
    )
    return rows


def describe_credit(total: xr.Dataset) -> dict[str, str]:
    """Return what the licence of the input asks to show with the results."""
    names = {
        "references": "To cite",
        "license": "Licence of the input",
        "acknowledgement": "Acknowledgement",
    }
    return {text: total.attrs[k] for k, text in names.items() if total.attrs.get(k)}


def make_rows(table: dict) -> str:
    """Return the rows of a table in HTML, in which you can click on addresses."""
    rows = []
    for name, value in table.items():
        text = re.sub(
            r"(https://[^\s,;)]*[^\s,;:.)])", r'<a href="\1">\1</a>', escape(str(value))
        )
        rows.append(f"<tr><th>{escape(str(name))}</th><td>{text}</td></tr>")
    return "\n".join(rows)


def unwrap(longitude: xr.DataArray) -> np.ndarray:
    """Return longitudes that keep increasing: 179, 180, 181 instead of 179, 180, -179."""
    return np.unwrap(longitude.values.astype(float), period=360)


def make_coarser(maps: xr.Dataset) -> xr.Dataset:
    """Return averages over square blocks of grid cells, if there are too many columns."""
    maps = maps.assign_coords(longitude=unwrap(maps.longitude))
    step = ceil(maps.sizes["longitude"] / MOST_COLUMNS)
    return maps.coarsen(latitude=step, longitude=step, boundary="pad").mean()


def pack(maps: np.ndarray) -> dict:
    """Return maps as a short text, that `unpack` in the page reads.

    We round the square root to 250 steps, because then small amounts stay visible too. Most
    of a map stays the same in the next frame, so the differences between them compress well.
    """
    root = np.sqrt(maps.clip(min=0))
    unit = float(root.max()) / 250 or 1.0
    steps = np.round(root / unit).astype("<i2")
    differences = np.diff(steps, axis=0, prepend=np.int16(0)).astype("<i2")
    text = base64.b64encode(gzip.compress(differences.tobytes(), mtime=0)).decode()
    return {"unit": unit, "text": text}


def get_outline(region: xr.DataArray) -> list[list[float]]:
    """Return lines around the region, and around everywhere it has been if it moves.

    Cells that are partly in the region count, so that small shapes show too.

    Each line is a list with a longitude, a latitude, the next longitude, et cetera.
    """
    if "time" in region.dims:
        region = region.max("time")
    region = region.transpose("latitude", "longitude")
    x, y = np.meshgrid(unwrap(region.longitude), region.latitude.values)
    half_x, half_y = abs(x[0, 1] - x[0, 0]) / 2, abs(y[1, 0] - y[0, 0]) / 2
    cells = shapely.box(x - half_x, y - half_y, x + half_x, y + half_y)
    return get_lines(shapely.union_all(cells[region.values > 0]).boundary)


def get_coastlines(maps: xr.Dataset) -> list[list[float]]:
    """Return the coastlines on the map, in the same form as `get_outline`."""
    try:
        from cartopy.io import shapereader

        west, east = maps.longitude.values[[0, -1]]
        south, north = sorted(maps.latitude.values[[0, -1]])
        width = east - west
        scale = "110m" if width > 180 else "50m" if width > 30 else "10m"
        file = shapereader.natural_earth(scale, "physical", "coastline")
        coast = shapely.union_all(list(shapereader.Reader(file).geometries()))
    except (ImportError, OSError) as error:
        warnings.warn(f"The report has no coastlines: {error}", stacklevel=2)
        return []
    # The map can go beyond 180 degrees
    copies = [
        shapely.transform(coast, lambda xy, x=x: xy + [x, 0]) for x in (-360, 0, 360)
    ]
    step = width / maps.sizes["longitude"]
    coast = shapely.union_all(
        shapely.clip_by_rect(
            copies, west - step, south - step, east + step, north + step
        )
    )
    return get_lines(coast.simplify(width / 2000))


def get_lines(shape: shapely.Geometry) -> list[list[float]]:
    """Return the coordinates of all lines in a shape."""
    lines = [line for line in shapely.get_parts(shape) if not line.is_empty]
    return [shapely.get_coordinates(line).round(3).ravel().tolist() for line in lines]
