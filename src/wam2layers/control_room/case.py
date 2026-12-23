"""One tracking experiment, in the form that the browser needs.

The browser gets three things:

- `meta`: the grid, the times and the settings, as JSON;
- `region`: the tagging region, a float32 for each grid cell;
- `time_slice`: the input of the model at one time, as raw float32 in the order in which the
  graphics card wants it. No conversion is needed in the browser.

And it can send a model state back, to get the usual output file: `to_netcdf`.
"""

import tempfile
from contextlib import chdir
from pathlib import Path
from threading import Lock

import cftime
import numpy as np
import pandas as pd
import xarray as xr
import yaml

from wam2layers.config import Config
from wam2layers.tracking.io import (
    input_path,
    load_tagging_region,
    output_path,
    read_or_retry,
    select_subdomain,
    write_output,
)
from wam2layers.tracking.shared import initialize_tagging_region
from wam2layers.utils.grid import get_grid_info

# The four channels of the two images that make up a time slice
CHANNELS = (
    ("fx_upper", "fy_upper", "fx_lower", "fy_lower"),
    ("s_upper", "s_lower", "evap", "precip"),
)
# The channels of the two images of the model state, for each tracking direction
STATE_CHANNELS = {
    "backward": (
        ("s_track_upper_restart", "s_track_lower_restart", "losses", "gains"),
        ("e_track", None, "tagged_precip", None),
    ),
    "forward": (
        ("s_track_upper_restart", "s_track_lower_restart", "losses", "gains"),
        ("p_track_lower", "p_track_upper", "tagged_evap", None),
    ),
}


class Case:
    def __init__(self, config_file: Path):
        self.id = Path(config_file).stem
        self.about = _first_comment(config_file)
        self.config = config = _load_config(config_file)
        self._open_file: tuple[str, xr.Dataset] | None = None
        self._lock = Lock()  # the netCDF library can't be used by two threads at once

        # Input times, enough to surround every moment of the experiment
        step = pd.Timedelta(config.input_frequency)
        day = config.tracking_start_date.replace(hour=0, minute=0, second=0)
        first = day + (config.tracking_start_date - day) // step * step
        count = -((first - config.tracking_end_date) // step) + 1
        self.times = [first + i * step for i in range(count)]
        self.step_seconds = step.total_seconds()

        self.grid = self._read(self.times[0]).drop_vars(
            ["latitude_bnds", "longitude_bnds"], errors="ignore"
        )
        self.shape = (self.grid.sizes["latitude"], self.grid.sizes["longitude"])
        if isinstance(config.tagging_region, Path):
            region = load_tagging_region(config)
            if region.ndim != 2:
                raise ValueError(
                    "The control room can't handle regions that change in time"
                )
            region = region.fillna(0).values
        else:
            region = initialize_tagging_region(
                config.tagging_region, self.grid.latitude, self.grid.longitude
            )
        self.region = region.astype("<f4")
        if self.region.shape != self.shape:
            raise ValueError(
                f"Region {self.region.shape} and data {self.shape} differ in shape"
            )

    def meta(self) -> dict:
        config = self.config
        area, dy, dx = get_grid_info(self.grid)
        lat, lon = self.grid.latitude.values, self.grid.longitude.values
        spacing = float(lon[1] - lon[0]) % 360
        return {
            "id": self.id,
            "about": self.about,
            "direction": config.tracking_direction,
            "nlat": self.shape[0],
            "nlon": self.shape[1],
            "lat0": float(lat[0]),
            "dlat": float(lat[1] - lat[0]),  # negative
            "lon0": float(lon[0]),
            "dlon": spacing,
            # As calculated by the Python model, so that the results can be compared exactly
            "area": area.astype(float).tolist(),
            "dx": dx[:, 0].astype(float).tolist(),
            "dy": float(dy),
            "periodic": config.periodic_boundary,
            "kvf": config.kvf,
            "timestep": config.timestep,
            # Times are in seconds since the first time slice
            "sliceSeconds": self.step_seconds,
            "slices": [t.strftime("%Y-%m-%d %H:%M") for t in self.times],
            "start": self._seconds(config.tracking_start_date),
            "end": self._seconds(config.tracking_end_date),
            "tagStart": self._seconds(config.tagging_start_date),
            "tagEnd": self._seconds(config.tagging_end_date),
        }

    def time_slice(self, index: int) -> bytes:
        """Input at one time: two images with four channels (see CHANNELS)."""
        ds = self._read(self.times[index])
        images = [
            np.stack([ds[v].values for v in names], axis=-1) for names in CHANNELS
        ]
        return np.stack(images).astype("<f4").tobytes()

    def state_to_dataset(self, state: bytes) -> xr.Dataset:
        """Give the numbers from the browser their names back."""
        images = np.frombuffer(state, "<f4").reshape(2, *self.shape, 4)
        output = xr.Dataset(coords=self.grid.coords)
        for image, names in zip(images, STATE_CHANNELS[self.config.tracking_direction]):
            for channel, name in enumerate(names):
                if name:
                    output[name] = (
                        ("latitude", "longitude"),
                        image[..., channel].copy(),
                    )
        return output

    def to_netcdf(self, state: bytes, seconds: float) -> tuple[str, bytes]:
        """Write a state as a normal output file, and return its name and content."""
        time = self.times[0] + pd.Timedelta(seconds=seconds)
        with tempfile.TemporaryDirectory() as folder, self._lock:
            config = self.config.model_copy(update={"output_folder": Path(folder)})
            write_output(self.state_to_dataset(state), time, config)
            path = Path(output_path(time, config))
            return path.name, path.read_bytes()

    def _seconds(self, time: cftime.datetime) -> float:
        return (time - self.times[0]).total_seconds()

    def _read(self, time) -> xr.Dataset:
        """Read one time. The file stays open: opening takes longer than reading."""
        path = input_path(time, self.config.preprocessed_data_folder)  # type: ignore[arg-type]
        with self._lock:
            if self._open_file is None or self._open_file[0] != path:
                if self._open_file:
                    self._open_file[1].close()
                self._open_file = (path, read_or_retry(path))
            ds = self._open_file[1].sel(time=time.strftime("%Y-%m-%dT%H:%M:%S"))
            ds = ds.drop_vars("time").squeeze()
            if self.config.tracking_domain is not None:
                ds = select_subdomain(ds, str(self.config.tracking_domain))
            return ds.load()


def _load_config(config_file) -> Config:
    """Paths in a config are relative to the config file, or else to the current folder.

    Loading a config creates its folders, so first look which of the two has the data.
    """
    config_file = Path(config_file).absolute()
    folder = str(yaml.safe_load(config_file.read_text())["preprocessed_data_folder"])
    if "://" in folder:
        return Config.from_yaml(config_file)
    for base in (config_file.parent, Path.cwd()):
        if any((base / Path(folder).expanduser()).glob("*_fluxes_storages.nc")):
            with chdir(base):
                return Config.from_yaml(config_file)
    raise FileNotFoundError(
        f"No preprocessed data in {folder}, needed by {config_file}"
    )


def _first_comment(config_file) -> str:
    """The comment at the top of a config file, as a description of the case."""
    lines = []
    for line in Path(config_file).read_text().splitlines():
        if not line.startswith("#"):
            break
        lines.append(line.lstrip("# "))
    text = " ".join(lines)
    return text if text.endswith(".") else ""  # a heading is not a description
