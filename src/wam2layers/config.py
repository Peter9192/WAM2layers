import logging
from pathlib import Path
from typing import Annotated, Literal, NamedTuple

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    FilePath,
    HttpUrl,
    PlainSerializer,
    ValidationInfo,
    field_validator,
    model_validator,
)

from wam2layers.utils.calendar import (
    CfDateTime,
    cftime_from_iso,
    fix_deprecated_frequency,
)

logger = logging.getLogger(__name__)


CALENDAR_TYPES = Literal[
    "standard",
    "gregorian",
    "proleptic_gregorian",
    "noleap",
    "365_day",
    "360_day",
    "julian",
    "all_leap",
    "366_day",
]


def read_date(value, info: ValidationInfo):
    """Read a date like "2021-07-15T23:00", in the calendar of the configuration."""
    if isinstance(value, str):
        return cftime_from_iso(value, info.data.get("calendar", "standard"))
    return value


Date = Annotated[
    CfDateTime,
    BeforeValidator(read_date),
    PlainSerializer(lambda date: date.strftime("%Y-%m-%dT%H:%M"), return_type=str),
]


class BoundingBox(NamedTuple):
    west: Annotated[float, Field(ge=-180, le=180)]
    south: Annotated[float, Field(ge=-80, le=80)]
    east: Annotated[float, Field(ge=-180, le=180)]
    north: Annotated[float, Field(ge=-80, le=80)]

    def __str__(self):
        return f"{self.west}, {self.south}, {self.east}, {self.north}"


def validate_region(region):
    """Check if region is existing path or valid bbox."""
    if isinstance(region, Path):
        return region.absolute()

    assert -180 <= region.west <= 180, "longitude should be between -180 and 180"
    assert -180 <= region.east <= 180, "longitude should be between -180 and 180"
    assert -80 <= region.north <= 80, "latitude should be between -80 and 80"
    assert -80 <= region.south <= 80, "latitude should be between -80 and 80"
    assert region.south < region.north, "south should be smaller than north"
    if region.west > region.east:
        logger.info("west > east, coordinates will be rolled around meridian")
    return region


class Config(BaseModel):
    # Pydantic configuration
    model_config = ConfigDict(
        validate_assignment=True,
        arbitrary_types_allowed=True,  # required for cftime
    )

    # Configuration settings
    filename_template: str
    """The filename pattern of the raw input data.

    Used to find the input files during preprocessing. The pattern will be
    interpreted during execution of the model to find the input data for each
    date and variable.

    For example, the following pattern:

    .. code-block:: yaml

        filename_template: /ERA5data/{year}/{month:02}/ERA5_{year}-{month:02d}-{day:02d}{levtype}_{variable}.nc

    will be converted to

    .. code-block:: python

        /ERA5data/2021/07/ERA5_2021-07-15_ml_u.nc

    for date 2022-07-15, variable u, and levtype "_ml" (note the underscore).
    """

    preprocessed_data_folder: HttpUrl | Path
    """Location where the pre-processed data should be stored.

    If it does not exist, it will be created during pre-processing.

    For example:

    .. code-block:: yaml

        preprocessed_data_folder: ~/floodcase_202107/preprocessed_data

    """

    calendar: CALENDAR_TYPES = "standard"
    """Which calendar the input data and preprocessed data is on.

    ERA5 uses the standard calendar, however future scenarios in earth system models
    can be on different calendars.

    For example:

    .. code-block:: yaml

        calendar: noleap
    """

    tracking_direction: Literal["forward", "backward"]
    """The tracking direction, either forward or backward.

    You have to specify if either forward or backward tracking should be performed.

    For example:

    .. code-block:: yaml

        tracking_direction: backward

    """

    tagging_region: Annotated[FilePath | BoundingBox, AfterValidator(validate_region)]
    """Subdomain delimiting the tagging region from which in forward mode
    evaporation is tagged (i.e., a source region) or from which in backward mode
    precipitation is tagged (i.e., a sink region)

    You can either specify a path that contains a netcdf file, a shapefile, or
    a bounding box of the form [west, south, east, north]:

    - The netcdf file should consist of ones (tagging region) and zeros
      (non-tagging region).
      Values between 0 and 1 are possible as well and can be used in case the
      region of interest overlaps with part of a grid cell.
    - All shapes in the shapefile together form the tagging region. Grid cells that
      are partly inside get a value between 0 and 1. The mask is also written to the
      debug directory in the output folder.
      The entire shapefile polygon needs to be inside -180, -80, 180, 80.
    - The bounding box should be inside -180, -80, 180, 80; if west > south, the
      coordinates will be rolled to retain a continous longitude, this can be used
      for studies crossing the antimeridian.

    The file should exist. If the netCDF file has a time dimension, the nearest
    field will be used as tagging region, and the time should still be between
    tagging_start_date and tagging_end_date. A dynamic tagging region is thus
    possible as well.
    TODO: test the dynamic tagging region in more detail.

    For example:

    .. code-block:: yaml

        tagging_region: /data/volume_2/era5_2021/tagging_region_global.nc
        tagging_region: tests/test_data/shape/Rhine.shp
        tagging_region: [0, 50, 10, 55]
    """

    tracking_domain: Annotated[BoundingBox, AfterValidator(validate_region)] | None = (
        None
    )
    """Subdomain delimiting the region considered during tracking.

    This is useful when you have global pre-processed data but you don't need
    global tracking.

    You can specify a bounding box of the form [west, south, east, north].

    The bounding box should be inside -180, -80, 180, 80; if west > south, the
    coordinates will be rolled to retain a continous longitude.

    If it is set to `null`, then it will use full domain of preprocessed data.

    Note that you should always set periodic_boundary to False if you use a
    subdomain that does not have all Earth's longitudes.

    For example:

    .. code-block:: yaml

        tracking_domain: [0, 50, 10, 55]

    """

    output_folder: Path
    """Location where output of tracking and analysis should be written.

    For example:

    .. code-block:: yaml

        output_folder: ~/floodcase_202107/output_data

    """

    preprocess_start_date: Date
    """Start date for preprocessing.

    Should be formatted as: `"YYYY-MM-DD[T]HH:MM"`. Start date < end date.
    The preprocess_start_date is included in the preprocessing.

    For example:

    .. code-block:: yaml

        preprocess_start_date: "2021-07-01T00:00"

    """

    preprocess_end_date: Date
    """End date for preprocessing.

    Should be formatted as: `"YYYY-MM-DD[T]HH:MM"`. Start date < end date.
    The preprocess_end_date is included in the preprocessing.

    For example:

    .. code-block:: yaml

        preprocess_end_date: "2021-07-15T23:00"
    """

    parallel_preprocess: bool = False
    """Run the preprocessor with multiple parallel processes.

    Optional configuration. Should be True of False.
    Parallel preprocessing is a lot faster but much more resource intensive.
    Note that this feature is still experimental, and needs more testing.

    For example:

    .. code-block:: yaml

        parallel_preprocess: True
    """

    parallel_processes: int | None = None
    """The number of parallel processes to use (if parallel processing is enabled).

    If this is left empty, the number of processes is set to the number of
    CPU threads available on your system. You can define a lower number to
    reduce the CPU and memory load.

    For example:

    .. code-block:: yaml

        parallel_processes: 4
    """

    tracking_start_date: Date
    """Start date for tracking.

    Should be formatted as: `"YYYY-MM-DD[T]HH:MM"`. Start date < end date, even if
    backtracking.
    When backward tracking the tracking_start_date is not given as output date.

    For example:

    .. code-block:: yaml

        tracking_start_date: "2021-07-01T00:00"

    """

    tracking_end_date: Date
    """Start date for tracking.

    Should be formatted as: `"YYYY-MM-DD[T]HH:MM"`. Start date < end date, even if
    backtracking.

    For example:

    .. code-block:: yaml

        tracking_end_date: "2021-07-15T23:00"
    """

    tagging_start_date: Date
    """Start date for tagging.

    For tracking individual (e.g. heavy precipitation) events, you can set the
    start and end date to something different than the total tracking start and
    end date, you can also indicate the hours that you want to track. The
    start date is included.

    Should be formatted as: `"YYYY-MM-DD[T]HH:MM"`. Start date < end date, even if
    backtracking.

    For example:

    .. code-block:: yaml

        tagging_start_date: "2021-07-13T00:00"

    """

    tagging_end_date: Date
    """End date for tagging.

    For tracking individual (e.g. heavy precipitation) events, you can set the
    start and end date to something different than the total tracking start and
    end date, you can also indicate the hours that you want to track. The
    end date is included.

    Should be formatted as: `"YYYY-MM-DD[T]HH:MM"`. Start date < end date, even if
    backtracking.

    For example:

    .. code-block:: yaml

        tagging_end_date: "2021-07-14T23:00"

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

    timestep: int
    """The longest timestep in seconds with which to perform the tracking.

    The data will be interpolated during model execution. A timestep is split
    into shorter steps where the moisture would otherwise move further than one
    grid cell (unless `fixed_timestep` is set). The result then hardly depends on
    the timestep: the steps are split anyway where the wind is strongest. The
    input_frequency should be divisible by the timestep.

    For example:

    .. code-block:: yaml

        timestep: 3600  # timestep in seconds

    """

    fixed_timestep: bool = False
    """Never split the timestep.

    Where the moisture would move further than one grid cell in one step, the
    fluxes are reduced instead, and a warning is logged. This was the only
    option before version 3.3.

    For example:

    .. code-block:: yaml

        fixed_timestep: true

    """

    output_frequency: Annotated[str, AfterValidator(fix_deprecated_frequency)]
    """Frequency at which to write output to file.
    TODO: clarify if this is used during preprocessing, tracking or both

    For example, for daily output files:

    .. code-block:: yaml

        output_frequency: '1d'

    """

    level_type: Literal["model_levels", "pressure_levels"]
    """Type of vertical levels in the raw input data.

    Can be either `model_levels` or `pressure_levels`.

    For example:

    .. code-block:: yaml

        level_type: model_levels

    """

    levels: list[int] | Literal["all"]
    """Which levels to use from the raw input data.

    A list of integers corresponding to the levels in the input data, or a
    subset thereof. Shorthand `"all"` will attempt to use all 137 ERA5 levels.

    For example:

    .. code-block:: yaml

        levels: [20,40,60,80,90,95,100,105,110,115,120,123,125,128,130,131,132,133,134,135,136,137]

    """

    restart: bool
    """Whether to restart from previous run.

    If set to `true`, this will attempt to read the output from a previous
    tracking run and continue from there. The output from the previous
    timestep must be available for this to work.
    TODO: test this more extensively

    For example:

    .. code-block:: yaml

        restart: False

    """

    periodic_boundary: bool
    """Whether to use period boundaries in the zonal direction.

    This should be used when working with global datasets.

    For example:

    .. code-block:: yaml

        periodic_boundary: true
    """

    kvf: float
    """net to gross vertical flux multiplication parameter
    TODO: test this more extensively

    For example:

    .. code-block:: yaml

        kvf: 3

    """

    advection_scheme: Literal[
        "upwind", "minmod", "van_leer", "mc", "superbee", "mpdata"
    ] = "upwind"
    """How the tracked moisture moves between grid cells.

    - upwind: what moves through the side of a cell is the flux times the fraction of
      tracked moisture in the cell it comes from. Simple and robust, but it smears out
      the tracked moisture, see the page on numerical diffusion.
    - minmod, van_leer, mc, superbee: add a correction that makes the scheme second
      order where the tracked fraction is smooth, with a flux limiter that avoids new
      peaks and dips. Less smearing, for a little more computation. From cautious
      (minmod) to sharp (superbee, which steepens smooth slopes). Experimental: see
      the page on other numerical schemes.
    - mpdata: repeat the upwind step with a flux that undoes most of its smearing.
      Also second order where the tracked fraction is smooth, never negative, but it
      can overshoot a little. Experimental, like the limiters.

    For example:

    .. code-block:: yaml

        advection_scheme: van_leer

    """

    strict_input_checks: bool = True
    """Whether to stop if the preprocessed data has the wrong structure.

    Before tracking, WAM2layers checks that the preprocessed data has all variables,
    that latitude decreases, longitude increases, both have equal steps, and that there
    are no missing values. If not, it stops with an error, because the results would
    probably be wrong. Unusual values, such as more than 100 kg m-2 of moisture in a
    layer, only give a warning.

    Set this to false to continue anyway, with a warning, for example if you are sure
    that your data is right.

    For example:

    .. code-block:: yaml

        strict_input_checks: false
    """

    layer_boundaries: list[float] | None = None
    """The boundaries between the layers, as a fraction of the surface pressure.

    From the bottom up, so the values decrease. A level belongs to the layer that
    contains the pressure at its middle. With n boundaries there are n + 1 layers,
    and the preprocessed data and the output have a `layer` dimension. Without this
    setting, there are two layers, split at `level_layer_boundary` or at the pressure
    set by `pressure_boundary_factor` and `pressure_boundary_offset`, and the files
    name the layers, as in `s_lower` and `s_upper`.

    For example, five layers:

    .. code-block:: yaml

        layer_boundaries: [0.9, 0.8, 0.65, 0.45]

    """

    face_fluxes: bool = False
    """Calculate the fluxes through the sides of the grid cells when preprocessing.

    The tracking needs the moisture flux through the east and the south side of each
    grid cell. By default, the preprocessed data holds the flux in each cell, summed
    over the levels of a layer, and the tracking takes the average of two neighbouring
    cells. With this setting, preprocessing averages the wind and the moisture of two
    neighbouring cells for each level first, and then sums over the levels. That keeps
    how wind and moisture vary together with height. The files then hold `fx_east` and
    `fy_south` instead of `fx` and `fy`. Experimental.

    For example:

    .. code-block:: yaml

        face_fluxes: true

    """

    level_layer_boundary: int = 111
    """Which level to use for the layer boundary.

    Defaults to layer number 111 (ERA5). The pressure at this boundary can be found
    in `WAM2layers/src/wam2layers/preprocessing/tableERA5model_to_pressure.csv`
    TODO: Check if this is a reasonable choice for boundary

    Any layer numbers greater than the specified one will be
    included in the lower layer.

    For example:

    .. code-block:: yaml

        level_layer_boundary: 111

    """

    pressure_boundary_factor: float = 0.72878581
    """Pressure level boundary multiplication factor.

    The layer boundary is placed at:
        A * P_surf + B
    Where `P_surf` is the air pressure at the surface (at this location and time),
        `A` is the `pressure_boundary_factor`,
        and `B` is the `pressure_boundary_offset`.

    The air above this point is in the upper layer, the rest in the lower layer. A
    level that crosses the boundary is split between the layers.

    Defaults together with pressure_boundary_offset to layer number 111 (ERA5).
    The pressure at this boundary can be found in
    `WAM2layers/src/wam2layers/preprocessing/tableERA5model_to_pressure.csv`

    For example:

    .. code-block:: yaml

        pressure_boundary_factor: 0.72878581

    """

    pressure_boundary_offset: float = 7438.803223
    """Pressure level boundary offset.

    The layer boundary is placed at:
        A * P_surf + B
    Where `P_surf` is the air pressure at the surface (at this location and time),
        `A` is the `pressure_boundary_factor`,
        and `B` is the `pressure_boundary_offset`.

    The air above this point is in the upper layer, the rest in the lower layer. A
    level that crosses the boundary is split between the layers.

    Defaults together with pressure_boundary_factor to layer number 111 (ERA5).
    The pressure at this boundary can be found in
    `WAM2layers/src/wam2layers/preprocessing/tableERA5model_to_pressure.csv`

    For example:

    .. code-block:: yaml

        pressure_boundary_offset: 7438.803223

    """

    @classmethod
    def from_yaml(cls, config_file):
        """Read settings from a configuration.yaml file.

        For example:

        .. highlight:: python
        .. code-block:: python

            from wam2layers.config import Config
            config = Config.from_yaml('../../cases/floodcase_2021.yaml')

        """
        with open(config_file) as f:
            settings = yaml.safe_load(f)

        return cls(**settings)

    @field_validator("levels", mode="before")
    @classmethod
    def _lowercase_all(cls, levels):
        """Until v3.3 only "All" was accepted, whereas "all" was documented."""
        return "all" if levels == "All" else levels

    @field_validator("preprocessed_data_folder", "output_folder")
    @classmethod
    def _expanduser(cls, path):
        """Resolve ~ in input paths."""
        if isinstance(path, Path):
            return path.expanduser().absolute()
        return path  # Leave URLs untouched

    @model_validator(mode="before")
    @classmethod
    def warn_about_unknown_settings(cls, settings):
        """A typo in an optional setting would otherwise go unnoticed."""
        for name in settings.keys() - cls.model_fields.keys():
            logger.warning(f"Ignoring unknown setting '{name}' in the configuration.")
        return settings

    @model_validator(mode="after")
    def check_date_order(self):
        if self.tracking_start_date > self.tracking_end_date:
            raise ValueError(
                "tracking_end_date should be later than tracking_start_date"
            )
        if self.tagging_start_date > self.tagging_end_date:
            raise ValueError("tagging_end_date should be later than tagging_start_date")
        if self.preprocess_start_date > self.preprocess_end_date:
            raise ValueError(
                "preprocess_end_date should be later than preprocess_start_date"
            )

        if self.tracking_domain is not None and self.periodic_boundary:
            logger.warning(
                "Periodic boundary set to true while using a subdomain. Are you sure?"
            )

        return self

    def to_file(self, fname: str | Path) -> None:
        """Export the configuration to a file.

        Note that any comments and formatting from an original yaml file is lost.
        """
        fpath = Path(fname)
        with fpath.open("w") as f:
            f.write(self.to_string())

    def to_string(self: "Config"):
        """Return the configuration as JSON."""
        return self.model_dump_json()
