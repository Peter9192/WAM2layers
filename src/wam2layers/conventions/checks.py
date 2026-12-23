"""Check that the preprocessed data is what the tracking expects.

A wrong structure gives an error, because the results would be wrong. Unusual values
only give a warning: we can't foresee all data that people use. Both can be overruled
with the setting `strict_input_checks`.
"""

import logging

import numpy as np
import xarray as xr

from wam2layers.conventions.layers import with_layers

logger = logging.getLogger(__name__)


# The range of values that we expect, in the units of the preprocessed data
USUAL_RANGE = {
    "s": (0, 100),  # kg m-2 per layer; the wettest columns hold about 80
    "fx": (-3000, 3000),  # kg m-1 s-1 per layer; strong atmospheric rivers reach 1500
    "fy": (-3000, 3000),
    "precip": (0, 0.05),  # kg m-2 s-1; 0.05 is 180 mm per hour
    "evap": (0, 0.002),  # kg m-2 s-1; dew counts as rain; 0.002 is 7 mm per hour
}


def find_problems(ds: xr.Dataset) -> tuple[list[str], list[str]]:
    """Return what is wrong with the structure of the data, and what is unusual."""
    ds = with_layers(ds)
    errors, unusual = [], []
    if missing := set(USUAL_RANGE) - set(ds):
        errors.append(f"missing variables: {', '.join(sorted(missing))}")

    for name, wanted in [("latitude", "decreasing"), ("longitude", "increasing")]:
        step = np.diff(ds[name].values)
        if not (step < 0 if wanted == "decreasing" else step > 0).all():
            errors.append(f"{name} should be {wanted}")
        elif np.ptp(step) > 1e-3 * abs(step[0]):
            errors.append(f"{name} should have equal steps")
    if (abs(ds.longitude) > 180).any():
        errors.append("longitude should be between -180 and 180")

    for name, (low, high) in USUAL_RANGE.items():
        if name not in ds:
            continue
        values = ds[name].values
        if n_missing := np.isnan(values).sum():
            errors.append(f"{name} has {n_missing} missing values")
        units = ds[name].attrs.get("units", "")
        if (smallest := np.nanmin(values)) < low:
            where = ""
            if "layer" in ds[name].dims:  # thin layers are the first to go negative
                below = (ds[name] < low).sum([d for d in ds[name].dims if d != "layer"])
                where = " (cells per layer, from the bottom up: "
                where += ", ".join(str(int(n)) for n in below.values) + ")"
            unusual.append(f"{name} is {smallest:.3g} {units}, less than {low}{where}")
        if (largest := np.nanmax(values)) > high:
            unusual.append(f"{name} is {largest:.3g} {units}, more than {high}")
    return errors, unusual


def check_input(ds: xr.Dataset, source: str, strict: bool = True) -> None:
    """Raise an error if the structure of the data is wrong, and warn if it is unusual.

    Arguments:
        ds: the preprocessed data
        source: where the data comes from, for the messages
        strict: if False, an error in the structure only gives a warning
    """
    errors, unusual = find_problems(ds)
    if errors and strict:
        raise ValueError(
            f"The data in {source} can't be used: {'; '.join(errors)}. If you are sure "
            "that it is right, set strict_input_checks to false in the configuration."
        )
    if problems := errors + unusual:
        logger.warning(f"Unusual data in {source}: {'; '.join(problems)}.")
