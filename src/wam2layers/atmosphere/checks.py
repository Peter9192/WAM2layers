"""Check that a dataset's fix gives what preprocessing takes.

At each level: the humidity q (kg/kg), the winds u and v (m/s), and the pressure at
the top and the bottom of the air that the level stands for, p_top and p_bottom (Pa).
At the surface: the pressure ps (Pa), and precipitation and evaporation, both
positive (kg m-2 s-1). Latitude decreases, longitude runs from -180 to 180.

How the levels cover the air is up to the dataset: model levels have their own edges;
for pressure levels, see utils.pressure_level_edges.
"""

import numpy as np
import xarray as xr


class ValidationError(Exception): ...


LEVEL_VARIABLES = ["q", "u", "v", "p_top", "p_bottom"]
SURFACE_VARIABLES = ["ps", "precip", "evap"]


def check(data: xr.Dataset) -> None:
    """Raise ValidationError if the data is not what preprocessing takes."""
    for name, dims in [(n, {"level"}) for n in LEVEL_VARIABLES] + [
        (n, set()) for n in SURFACE_VARIABLES
    ]:
        if name not in data.data_vars:
            raise ValidationError(
                f"Variable '{name}' is missing from the atmosphere data.\n"
                f" Variables present in data: {list(data.data_vars)}."
            )
        expected = dims | {"latitude", "longitude"}
        if set(data[name].dims) != expected:
            raise ValidationError(
                f"Variable '{name}' should have the dimensions {sorted(expected)}, "
                f"not {data[name].dims}."
            )
    latitude, longitude = data["latitude"].values, data["longitude"].values
    if not (np.diff(latitude) < 0).all():
        raise ValidationError("Latitude should decrease, from north to south.")
    if not ((-180 <= longitude) & (longitude <= 180)).all():
        raise ValidationError("Longitude should run from -180 to 180.")
    for name in data.data_vars:
        if (nans := int(data[name].isnull().sum())) > 0:
            raise ValidationError(f"{nans} NaN values found in variable '{name}'")
