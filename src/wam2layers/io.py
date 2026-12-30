"""Read and write the files of the tracking.

The tracking itself doesn't know about files: see `tracking.py`.
"""

import xarray as xr

from wam2layers.preprocessing import close_balance


def add_transport(old: xr.Dataset) -> xr.Dataset:
    """Return data of older versions in the format of now, with the average transport.

    Older files have fx and fy at one moment instead of the average, no vertical flux, and a
    variable for each layer.
    """
    layers = old[["precip", "evap"]]
    for name in ["s", "fx", "fy"]:
        lower_and_upper = [old[f"{name}_lower"], old[f"{name}_upper"]]
        layers[name] = xr.concat(lower_and_upper, "layer")
    for name in ["fx", "fy"]:
        layers[name] = (layers[name].shift(time=1) + layers[name]) / 2
    return close_balance(layers)
