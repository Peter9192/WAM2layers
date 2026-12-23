"""One tracking experiment in memory: grid, forcing and settings.

All arrays are [time, layer, latitude, longitude], layer 0 is the highest, latitude decreases.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

RADIUS = 6.371e6  # [m]
MAIN_DEGREE = 111089.56  # [m] length of a degree in main; 6371 km would give 111194.93


@dataclass
class Case:
    lat: np.ndarray
    lon: np.ndarray
    s: np.ndarray  # [kg m-2]
    fx: np.ndarray  # [kg m-1 s-1] eastward
    fy: np.ndarray  # [kg m-1 s-1] northward
    evap: np.ndarray  # [time, lat, lon], [kg m-2 s-1]
    precip: np.ndarray
    tag: np.ndarray  # [lat, lon], 0 to 1
    interval: float  # [s] between two times of the input
    start: float  # [s] tracking window, relative to the first time of the input
    end: float
    tag_start: float
    tag_end: float
    backward: bool = True
    kvf: float = 3.0
    periodic: bool = False
    timestep: float = 480.0

    def but(self, **changes):
        return replace(self, **changes)

    # Geometry

    @property
    def area(self):
        """Exact area of the cells [m2]."""
        half = 0.5 * abs(self.lon[1] - self.lon[0])
        half_lat = 0.5 * abs(self.lat[1] - self.lat[0])
        north = np.radians(np.minimum(self.lat + half_lat, 90.0))
        south = np.radians(np.maximum(self.lat - half_lat, -90.0))
        return RADIUS**2 * np.radians(2 * half) * (np.sin(north) - np.sin(south))

    def face_fluxes(self, fx, fy, main_geometry=False):
        """Water through the faces [kg s-1]: u [.., ny, nx+1] eastward, v [.., ny+1, nx] southward.

        There is no flux through the outer edge of the domain: the outer ring of cells
        counts as outside, just like in main.
        """
        dlon, dlat = abs(self.lon[1] - self.lon[0]), abs(self.lat[1] - self.lat[0])
        u = np.zeros(fx.shape[:-1] + (fx.shape[-1] + 1,))
        v = np.zeros(fy.shape[:-2] + (fy.shape[-2] + 1, fy.shape[-1]))
        dy = np.radians(dlat) * RADIUS
        lat_face = np.radians(0.5 * (self.lat[1:] + self.lat[:-1]))
        dx = (np.radians(dlon) * RADIUS * np.cos(lat_face))[:, None]
        if main_geometry:
            dy = dlat * MAIN_DEGREE
        u[..., 1:-1] = 0.5 * (fx[..., 1:] + fx[..., :-1]) * dy
        if self.periodic:
            u[..., 0] = u[..., -1] = 0.5 * (fx[..., 0] + fx[..., -1]) * dy
        if main_geometry:
            half = 0.5 * dlon
            dxc = 0.5 * (
                np.cos(np.radians(self.lat + half)) + np.cos(np.radians(self.lat - half))
            )
            fdx = fy * (dlon * MAIN_DEGREE * dxc)[:, None]
            v[..., 1:-1, :] = -0.5 * (fdx[..., 1:, :] + fdx[..., :-1, :])
        else:
            v[..., 1:-1, :] = -0.5 * (fy[..., 1:, :] + fy[..., :-1, :]) * dx
        return u, v

    # Interpolation in time

    def at(self, name, seconds):
        """Linear interpolation in time between two times of the input."""
        data = getattr(self, name)
        i, weight = divmod(seconds / self.interval, 1)
        i = int(i)
        first = data[i].astype("f8")
        return first if weight == 0 else first + weight * (data[i + 1] - first)

    def rain_and_evap(self, seconds, by_interval=False):
        """Precipitation and evaporation at a time.

        ERA5 gives the amounts over the hour *before* each time. `by_interval` uses that;
        otherwise they are treated as values at that time, and interpolated, like in main.
        """
        if by_interval:
            i = min(int(np.ceil(seconds / self.interval - 1e-9)), len(self.evap) - 1)
            return self.precip[i].astype("f8"), self.evap[i].astype("f8")
        return self.at("precip", seconds), self.at("evap", seconds)

    def is_tagged(self, t0, t1):
        """Same rule as main: the time where the step starts (in the tracking direction)."""
        return self.tag_start <= (t1 if self.backward else t0) <= self.tag_end

    def steps(self, dt=None):
        """Yield (t0, t1) of each step in the order of tracking, with t0 < t1."""
        dt = dt or self.timestep
        n = int((self.end - self.start) / dt + 1e-9)
        for i in range(n):
            if self.backward:
                yield self.end - (i + 1) * dt, self.end - i * dt
            else:
                yield self.start + i * dt, self.start + (i + 1) * dt


def load_case(config_path, root=None, data=None) -> Case:
    """Read a WAM2layers config and its preprocessed data into memory.

    Paths in the config are relative to `root` (default: the folder of the config).
    `data` overrules the folder with preprocessed data.
    """
    config_path = Path(config_path)
    root = Path(root or config_path.parent)
    config = yaml.safe_load(config_path.read_text())
    folder = Path(data) if data else root / config["preprocessed_data_folder"]
    start, end, tag_start, tag_end = (
        pd.Timestamp(config[key])
        for key in (
            "tracking_start_date",
            "tracking_end_date",
            "tagging_start_date",
            "tagging_end_date",
        )
    )
    files = [
        folder / f"{day:%Y-%m-%d}_fluxes_storages.nc"
        for day in pd.date_range(start.floor("D"), end.floor("D"))
    ]
    names = ["s", "fx", "fy"]
    parts = {name: [] for name in names + ["evap", "precip"]}
    times = []
    for path in files:
        with xr.open_dataset(path) as ds:
            ds = ds.sel(time=slice(start.floor("D"), end))
            for name in names:
                layers = [ds[f"{name}_{layer}"].values for layer in ("upper", "lower")]
                parts[name].append(np.stack(layers, axis=1))
            for name in ("evap", "precip"):
                parts[name].append(ds[name].values)
            times.append(ds.time.values)
            lat, lon = ds.latitude.values.astype("f8"), ds.longitude.values.astype("f8")
    times = np.concatenate(times)
    interval = (times[1] - times[0]) / np.timedelta64(1, "s")
    seconds = lambda t: float((t - pd.Timestamp(times[0])).total_seconds())

    region = config["tagging_region"]
    if isinstance(region, str):
        with xr.open_dataset(root / region) as ds:
            tag = ds[list(ds.data_vars)[0]].values.squeeze().astype("f8")
    else:
        west, south, east, north = region
        tag = np.outer((lat >= south) & (lat <= north), (lon >= west) & (lon <= east)) * 1.0
    return Case(
        lat=lat,
        lon=lon,
        **{name: np.concatenate(values) for name, values in parts.items()},
        tag=np.nan_to_num(tag),
        interval=interval,
        start=seconds(start),
        end=seconds(end),
        tag_start=seconds(tag_start),
        tag_end=seconds(tag_end),
        backward=config["tracking_direction"] == "backward",
        kvf=float(config.get("kvf", 3)),
        periodic=bool(config.get("periodic_boundary", False)),
        timestep=float(config["timestep"]),
    )


def coarser_input(case: Case, hours=1, cells=1) -> Case:
    """The same case, as if the input had a coarser resolution.

    States and fluxes are taken every `hours` steps; rain and evaporation are the mean over the
    interval before. In space all fields are means over cells x cells.
    """
    case = case.but()
    if hours > 1:
        last = (len(case.s) - 1) // hours * hours + 1
        for name in ("s", "fx", "fy"):
            setattr(case, name, getattr(case, name)[:last:hours])
        for name in ("evap", "precip"):
            x = getattr(case, name)[:last]
            mean = x[1:].reshape((-1, hours) + x.shape[1:]).mean(axis=1)
            setattr(case, name, np.concatenate([x[:1], mean]))
        case.interval *= hours
    if cells > 1:
        ny, nx = (size // cells * cells for size in case.tag.shape)
        weight = case.area[:ny, None]

        def mean(x):
            y = (x[..., :ny, :nx] * weight).reshape(x.shape[:-2] + (ny // cells, cells, nx // cells, cells))
            w = np.broadcast_to(weight, (ny, nx)).reshape(ny // cells, cells, nx // cells, cells)
            return (y.sum(axis=(-3, -1)) / w.sum(axis=(1, 3))).astype(x.dtype)

        for name in ("s", "fx", "fy", "evap", "precip", "tag"):
            setattr(case, name, mean(getattr(case, name)))
        case.lat = case.lat[:ny].reshape(-1, cells).mean(axis=1)
        case.lon = case.lon[:nx].reshape(-1, cells).mean(axis=1)
    return case
