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
    WithJsonSchema,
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
    """Read a date like "2021-07-15T23:00", in the calendar of the raw data."""
    if isinstance(value, str):
        raw_data = info.data.get("raw_data")
        return cftime_from_iso(value, raw_data.calendar if raw_data else "standard")
    return value


Date = Annotated[
    CfDateTime,
    BeforeValidator(read_date),
    PlainSerializer(lambda date: date.strftime("%Y-%m-%dT%H:%M"), return_type=str),
    WithJsonSchema({"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$"}),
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


class Settings(BaseModel):
    """A section of the config; unknown settings give a warning."""

    # The docstring below each field is its description in the JSON schema, so that
    # the config form in the documentation shows the same help as the reference.
    model_config = ConfigDict(validate_assignment=True, use_attribute_docstrings=True)

    @model_validator(mode="before")
    @classmethod
    def warn_about_unknown_settings(cls, settings):
        """A typo in an optional setting would otherwise go unnoticed."""
        if isinstance(settings, dict):
            for name in settings.keys() - cls.model_fields.keys():
                logger.warning(
                    f"Ignoring unknown setting '{name}' in the configuration."
                )
        return settings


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


class ForcingSettings(Settings):
    """The forcing data: where it comes from, where to keep it, and its layers.

    Under `forcing_data:` in the config file. The forcing data is the moisture and its
    fluxes in each layer, with precipitation and evaporation, at each input time. It
    is made from the raw data on the fly, or read from a store that was made before.
    The layer settings are kept in a store, and compared when the store is opened.
    """

    source: Literal["raw_data"] | HttpUrl | Path = "raw_data"
    """Where the forcing data comes from, `raw_data` or a forcing store.

    With `raw_data`, it is made from the raw data when the model needs it. Otherwise
    this is the folder or the URL of a store that was made before, by WAM2layers here
    or elsewhere (for example on the 4TU OPeNDAP server).

    For example:

    .. code-block:: yaml

        source: raw_data
        source: https://opendap.4tu.nl/thredds/dodsC/data2/djht/f2c4ba20-ac3b-4d3b-a2c1-a5a2f36c3ce9/1/
    """

    store: Path | None = None
    """A folder to keep the forcing data in, and to use it from next time.

    The forcing data of each day is written here when it is first made, and read from
    here when it is needed again. `wam2layers preprocess` fills it without tracking.
    A store keeps the settings it was made with; opening it with other settings is an
    error (or a warning, with `strict_input_checks: false`).

    For example:

    .. code-block:: yaml

        store: ~/floodcase_202107/forcing_data
    """

    overwrite: bool = False
    """Make the forcing data again, even for days that are in the store already.

    For example:

    .. code-block:: yaml

        overwrite: true
    """

    start_date: str | None = None
    """The first time for `wam2layers preprocess`; by default `tracking_start_date`.

    Can be earlier than the tracking period, so that the store serves other runs too.
    Formatted as `"YYYY-MM-DD[T]HH:MM"`.

    For example:

    .. code-block:: yaml

        start_date: "2021-07-01T00:00"
    """

    @field_validator("source", "store")
    @classmethod
    def _expanduser(cls, path):
        """Resolve ~ in paths; leave URLs as they are."""
        return path.expanduser().absolute() if isinstance(path, Path) else path

    end_date: str | None = None
    """The last time for `wam2layers preprocess`; by default `tracking_end_date`.

    For example:

    .. code-block:: yaml

        end_date: "2021-07-15T23:00"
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
    in `WAM2layers/src/wam2layers/datasets/tableERA5model_to_pressure.csv`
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
    `WAM2layers/src/wam2layers/datasets/tableERA5model_to_pressure.csv`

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
    `WAM2layers/src/wam2layers/datasets/tableERA5model_to_pressure.csv`

    For example:

    .. code-block:: yaml

        pressure_boundary_offset: 7438.803223

    """


LAYER_SETTINGS = {
    "layer_boundaries",
    "face_fluxes",
    "level_layer_boundary",
    "pressure_boundary_factor",
    "pressure_boundary_offset",
}


V3_RAW = {"filename_template": "location", "calendar": "calendar"}
V3_RAW |= {name: name for name in ["input_frequency", "level_type", "levels"]}
V3_FORCING = {"preprocess_start_date": "start_date", "preprocess_end_date": "end_date"}
V3_FORCING |= {name: name for name in LAYER_SETTINGS}
V3_FORCING |= {name: name for name in ["parallel_preprocess", "parallel_processes"]}


def upgrade_v3(settings: dict) -> dict:
    """Return the settings of a v3 config in the sections of this one.

    The preprocessed data folder becomes the store, or the source if it is a URL.
    """
    settings = dict(settings)
    raw = {new: settings.pop(old) for old, new in V3_RAW.items() if old in settings}
    forcing = {
        new: settings.pop(old) for old, new in V3_FORCING.items() if old in settings
    }
    if "preprocessed_data_folder" in settings:
        folder = str(settings.pop("preprocessed_data_folder"))
        forcing["source" if folder.startswith("http") else "store"] = folder
    if "output_folder" in settings:
        settings["output_data"] = settings.pop("output_folder")
    return settings | {"raw_data": raw, "forcing_data": forcing}


class Config(Settings):
    """All settings of a run: the raw data, the forcing data, and the tracking.

    The settings in `raw_data` and the layer settings in `forcing_data` make the
    forcing data; the other settings are what a run does with it.
    """

    model_config = ConfigDict(
        validate_assignment=True,
        arbitrary_types_allowed=True,  # required for cftime
        use_attribute_docstrings=True,
    )

    raw_data: RawDataSettings
    """The raw data, with its dataset, location, calendar, time step and levels.

    For example:

    .. code-block:: yaml

        raw_data:
          dataset: era5
          location: ./ERA5/ERA5_{year}-{month:02d}-{day:02d}{levtype}_{variable}.nc
          input_frequency: 1h
          level_type: model_levels
          levels: all
    """

    forcing_data: ForcingSettings = ForcingSettings()
    """The forcing data, with its source, a store to keep it in, and the layers.

    For example, made from the raw data and kept for next time:

    .. code-block:: yaml

        forcing_data:
          source: raw_data
          store: ./forcing_data
    """

    output_data: Path
    """The folder for the output of the tracking, and the log files.

    For example:

    .. code-block:: yaml

        output_data: ~/floodcase_202107/output_data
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

    The bounding box should be inside -180, -80, 180, 80; if west > east, the
    coordinates will be rolled to retain a continous longitude.

    If it is set to `null`, then it will use full domain of preprocessed data.

    Note that you should always set periodic_boundary to False if you use a
    subdomain that does not have all Earth's longitudes.

    For example:

    .. code-block:: yaml

        tracking_domain: [0, 50, 10, 55]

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
    """End date for tracking.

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
        if "raw_data" not in settings:
            logger.warning(
                f"{config_file} has the settings of WAM2layers v3; they are read as "
                "raw_data, forcing_data and output_data. To update the file, see "
                "trailblaze/upgrade_config.py."
            )
            settings = upgrade_v3(settings)
        return cls(**settings)

    @field_validator("output_data")
    @classmethod
    def _expanduser(cls, path):
        """Resolve ~ in paths."""
        return path.expanduser().absolute()

    @classmethod
    def from_output(cls, path) -> "Config":
        """Return the config of a run, from one of its output files."""
        import xarray as xr

        with xr.open_dataset(path) as ds:
            return cls.model_validate_json(ds.attrs["WAM2Layers_config"])

    @property
    def forcing_period(self) -> tuple[CfDateTime, CfDateTime]:
        """The first and last time for `wam2layers preprocess`."""
        calendar = self.raw_data.calendar
        start = self.forcing_data.start_date
        end = self.forcing_data.end_date
        return (
            cftime_from_iso(start, calendar) if start else self.tracking_start_date,
            cftime_from_iso(end, calendar) if end else self.tracking_end_date,
        )

    def forcing_settings(self) -> dict:
        """The settings that make the forcing data, as a forcing store keeps them."""
        return {
            "raw_data": self.raw_data.model_dump(mode="json", exclude={"location"}),
            "layers": self.forcing_data.model_dump(mode="json", include=LAYER_SETTINGS),
        }

    @model_validator(mode="after")
    def check_date_order(self):
        if self.tracking_start_date > self.tracking_end_date:
            raise ValueError(
                "tracking_end_date should be later than tracking_start_date"
            )
        if self.tagging_start_date > self.tagging_end_date:
            raise ValueError("tagging_end_date should be later than tagging_start_date")
        start, end = self.forcing_period
        if start > end:
            raise ValueError("forcing_data: end_date should be later than start_date")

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
