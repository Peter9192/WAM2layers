"""Check that data follows the conventions of WAM2layers, so that you can track with it.

Use `check_input` for all checks at once. Each of the others returns a list of problems.
"""

import logging

import numpy as np
import shapely
import xarray as xr

from wam2layers.reference.variables import INPUT_VARIABLES, WITH_LAYERS
from wam2layers.utils.grid import Box, get_corners, get_dims, is_projected

logger = logging.getLogger(__name__)


def check_input(wam_input: xr.Dataset, box: Box | None = None) -> None:
    """Give an error if the structure is wrong, and a warning for unusual values.

    Not all mistakes can be found this way, so also look at the residual, see `log_balance`.
    """
    wrong = check_variables(wam_input)
    if not wrong:  # the other checks need all variables
        wrong += check_layers(wam_input)
        wrong += check_grid(wam_input)
        wrong += check_time(wam_input)
        wrong += check_missing_values(wam_input)
    if wrong:
        raise ValueError(f"This input can't be used: {'; '.join(wrong)}")

    unusual = check_range(wam_input) + check_unknown_intervals(wam_input)
    unusual += check_credit(wam_input) + check_box(wam_input, box)
    if unusual:
        logger.warning(f"Unusual input: {'; '.join(unusual)}")


def check_tracking_input(wam_input: xr.Dataset) -> list[str]:
    """Return what is wrong or unusual in input that we are about to track with.

    This also works for files of older versions and for your own, so it doesn't look at units,
    names and credit. Each problem starts with the name of what it is about.
    """
    problems = check_grid(wam_input) + check_missing_values(wam_input)
    return problems + check_range(wam_input)


def check_variables(wam_input: xr.Dataset) -> list[str]:
    """All variables exist, with the right units and dimensions."""
    wrong = []
    for name, (units, _, _, description) in INPUT_VARIABLES.items():
        dims = ["time", *get_dims(wam_input)] + ["layer"] * (name in WITH_LAYERS)
        if name not in wam_input or set(wam_input[name].dims) != set(dims):
            wrong.append(f"{name} ({description}) should exist, with dimensions {dims}")
        elif wam_input[name].attrs.get("units") != units:
            wrong.append(f"{name} should have the attribute units, with '{units}'")
    if "time_bnds" not in wam_input:
        wrong.append("time_bnds should exist")
    return wrong


def check_layers(wam_input: xr.Dataset) -> list[str]:
    """The lower layer comes first."""
    if list(wam_input.layer.values) != ["lower", "upper"]:
        return ["the layers should be 'lower' and 'upper', in that order"]
    return []


def check_grid(wam_input: xr.Dataset) -> list[str]:
    """Latitude decreases and longitude increases from -180 to 180, both in equal steps.

    A region can have one gap, for example if it crosses the antimeridian. Climate models
    can have latitudes with steps that differ by almost 1%.

    A grid on a flat map has another check: the first row is in the north, and the first column
    in the west.
    """
    if is_projected(wam_input):
        southward = -np.diff(wam_input.latitude, axis=0)
        eastward = (np.diff(wam_input.longitude, axis=1) + 180) % 360 - 180
        if (southward > 0).all() and (eastward > 0).all():
            return []
        return ["the grid should start in the north west, with rows to the east"]

    wrong = []
    steps = -np.diff(wam_input.latitude)
    if (steps <= 0).any() or np.ptp(steps) > 0.01 * steps.mean():
        wrong.append("latitude should decrease in equal steps")

    longitude = wam_input.longitude.values
    steps = np.diff(longitude, append=longitude[0] + 360)
    if (steps <= 0).any() or (abs(longitude) > 180).any():
        wrong.append("longitude should increase, and be between -180 and 180")
    elif (steps > 1.01 * steps.min()).sum() > 1:  # one gap: the rest of the world
        wrong.append("longitude should have equal steps")
    return wrong


def check_time(wam_input: xr.Dataset) -> list[str]:
    """Times have equal steps, and time_bnds has the interval that ends at each time."""
    wrong = []
    times = wam_input.time.values
    if len(set(np.diff(times))) > 1:
        wrong.append("time should have equal steps")
    start, end = wam_input.time_bnds.transpose("time", "bnds").values.T
    if (end != times).any() or (start[1:] != times[:-1]).any():
        wrong.append(
            "each interval in time_bnds should end at time, and start at the last"
        )
    return wrong


def check_missing_values(wam_input: xr.Dataset) -> list[str]:
    """Nothing is missing, except for complete intervals at the start of the data.

    The vertical flux and the residual are also missing at the edges of a region.
    """
    wrong = []
    for name in ["s", "fx", "fy", "precip", "evap"]:
        missing = missing_fraction(wam_input[name])
        if ((missing > 0) & (missing < 1)).any() or (name == "s" and missing.any()):
            wrong.append(f"{name} has missing values")
    return wrong


def check_unknown_intervals(wam_input: xr.Dataset) -> list[str]:
    """The averages are known for all intervals, except the one before the first time."""
    averages = [wam_input[name] for name in ["fx", "fy", "precip", "evap"]]
    unknown = sum(missing_fraction(average) == 1 for average in averages) > 0
    unknown[0] = False  # we start tracking at the first time, so that's not needed
    if not unknown.any():
        return []
    times = unknown.time[unknown.values].dt.strftime("%Y-%m-%d %H:%M").values
    return [f"you can't track through the intervals before {', '.join(times)}"]


def check_range(wam_input: xr.Dataset) -> list[str]:
    """Values are normal. This finds many wrong units, and evaporation that is negative."""
    unusual = []
    for name, (units, lowest, highest, _) in INPUT_VARIABLES.items():
        if name not in wam_input:  # the tracking doesn't need the residual
            continue
        low, high = float(wam_input[name].min()), float(wam_input[name].max())
        if low < lowest or high > highest:
            unusual.append(
                f"{name} is between {low:.3g} and {high:.3g} {units}, and we expect "
                f"{lowest} to {highest}. Check the units and sign"
            )
    return unusual


def check_box(wam_input: xr.Dataset, box: Box | None) -> list[str]:
    """The grid covers the box that you want."""
    if box is None:
        return []
    west, south, east, north = box
    problem = f"the data doesn't cover the whole box {box}"
    if is_projected(wam_input):
        cells = get_corners(wam_input)
        edges = [cells[0, :, 0], cells[:, -1, 1], cells[-1, ::-1, 2], cells[::-1, 0, 3]]
        outline = shapely.Polygon(np.concatenate(edges))
        # The corner of the box can be in a cell of which the centre is outside
        size = abs(float(wam_input.latitude[1, 0] - wam_input.latitude[0, 0]))
        covered = outline.buffer(1.5 * size).covers(shapely.box(*box))
        return [] if covered else [problem]

    latitude, longitude = wam_input.latitude, (wam_input.longitude - west) % 360
    step = 1.5 * abs(float(latitude[1] - latitude[0]))
    covered = (
        latitude.min() < south + step
        and latitude.max() > north - step
        and longitude.min() < step
        and longitude.max() > (east - west) % 360 - step
    )
    return [] if covered else [problem]


def check_credit(wam_input: xr.Dataset) -> list[str]:
    """It says who made the data, how to cite it, and what the licence is."""
    needed = ["source", "references", "license"]
    missing = [name for name in needed if not wam_input.attrs.get(name)]
    if not missing:
        return []
    message = (
        f"the attributes {', '.join(missing)} are missing. Everything that you make from this "
        "data needs them, to give credit to its makers"
    )
    return [message]


def missing_fraction(values: xr.DataArray) -> xr.DataArray:
    """Return which part of the values is missing at each time."""
    return values.isnull().mean([dim for dim in values.dims if dim != "time"])
