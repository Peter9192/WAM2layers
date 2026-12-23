"""The settings of the forcing data: its source, a store, and the layers."""

from pathlib import Path
from typing import Literal

from pydantic import (
    HttpUrl,
    field_validator,
)

from wam2layers.config.settings import Settings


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
    in `WAM2layers/src/wam2layers/atmosphere/tableERA5model_to_pressure.csv`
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
    `WAM2layers/src/wam2layers/atmosphere/tableERA5model_to_pressure.csv`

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
    `WAM2layers/src/wam2layers/atmosphere/tableERA5model_to_pressure.csv`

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
