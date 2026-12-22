"""The settings of the atmosphere data: which dataset, where, and how."""

from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    field_validator,
)

from wam2layers.config.settings import CALENDAR_TYPES, Settings
from wam2layers.utils.calendar import (
    fix_deprecated_frequency,
)


class RawDataSettings(Settings):
    """What the forcing data is made from: a dataset, and where it is.

    Under `raw_data:` in the config file. Except for `location`, these settings are
    kept in a forcing store, and compared when the store is opened.
    """

    dataset: Literal["era5", "arco-era5", "cmip6", "ukesm"] = "era5"
    """Which dataset the raw data is.

    - era5: ERA5 in netCDF files as the Climate Data Store gives them
    - arco-era5: ERA5 in the cloud, as one Zarr store (pressure levels only)
    - cmip6: CMIP6 in netCDF files as ESGF gives them (pressure levels only)
    - ukesm: UKESM1-3-LL of CMIP7 on model levels (experimental)

    For example:

    .. code-block:: yaml

        dataset: era5
    """

    location: str | None = None
    """Where the raw data is, as a file name pattern or a URL.

    For files, the pattern is filled in for each date and variable. For example,
    the pattern

    .. code-block:: yaml

        location: /ERA5data/{year}/{month:02}/ERA5_{year}-{month:02d}-{day:02d}{levtype}_{variable}.nc

    becomes `/ERA5data/2021/07/ERA5_2021-07-15_ml_u.nc` for 15 July 2021, variable
    u, and levtype "_ml" (note the underscore). For ARCO-ERA5 it is the URL of the
    Zarr store, by default the one of Google.

    The location is not compared with that of a store: data that moved to another
    disk is still the same data.
    """

    calendar: CALENDAR_TYPES = "standard"
    """Which calendar the input data and preprocessed data is on.

    ERA5 uses the standard calendar, however future scenarios in earth system models
    can be on different calendars.

    For example:

    .. code-block:: yaml

        calendar: noleap
    """

    input_frequency: Annotated[str, AfterValidator(fix_deprecated_frequency)]
    """Time frequency of the raw input data.

    This refers to the time frequency of the climate or weather model data
    data. Primarily used during the preprocessing, but the setting does carry
    over to the tracking as well.
    TODO: Enable surface fluxes and atmospheric fluxes to have different
    frequencies, which may happen with some data sets.

    For example:

    .. code-block:: yaml

        input_frequency: '1h'

    """

    level_type: Literal["model_levels", "pressure_levels"]
    """Type of vertical levels in the raw input data.

    Can be either `model_levels` or `pressure_levels`.

    For example:

    .. code-block:: yaml

        level_type: model_levels

    """

    levels: list[int] | Literal["all"] = "all"
    """Which levels to use from the raw input data.

    A list of integers corresponding to the levels in the input data, or a
    subset thereof. Shorthand `"all"` will attempt to use all 137 ERA5 levels.

    For example:

    .. code-block:: yaml

        levels: [20,40,60,80,90,95,100,105,110,115,120,123,125,128,130,131,132,133,134,135,136,137]

    """

    @field_validator("levels", mode="before")
    @classmethod
    def _lowercase_all(cls, levels):
        """Until v3.3 only "All" was accepted, whereas "all" was documented."""
        return "all" if levels == "All" else levels
