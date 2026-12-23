"""Config, preprocessed data and output files. The only module that knows about files."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

from linearwam.physics import Weather


@dataclass
class Config:
    """The options of a WAM2layers config file that this model uses."""

    preprocessed_data_folder: str
    output_folder: str
    tracking_direction: str
    tracking_start_date: np.datetime64
    tracking_end_date: np.datetime64
    tagging_start_date: np.datetime64
    tagging_end_date: np.datetime64
    tagging_region: list | str
    timestep: int
    input_frequency: np.timedelta64
    output_frequency: np.timedelta64
    kvf: float = 3
    periodic_boundary: bool = False
    restart: bool = False
    tracking_domain: list | None = None
    filename_template: str = ""
    preprocess_start_date: np.datetime64 | None = None
    preprocess_end_date: np.datetime64 | None = None
    level_type: str = "model_levels"
    levels: list | str = "all"
    level_layer_boundary: int = 111
    pressure_boundary_factor: float = 0.72878581
    pressure_boundary_offset: float = 7438.803223
    other: dict = field(default_factory=dict)  # options that we ignore

    @classmethod
    def from_yaml(cls, path, **changes):
        options = yaml.safe_load(Path(path).read_text()) | changes
        for key in options:
            if key.endswith("_date"):
                options[key] = np.datetime64(options[key], "s")
            elif key.endswith("_frequency"):
                number, unit = options[key][:-1] or "1", options[key][-1]
                options[key] = np.timedelta64(int(number), unit.upper() if unit == "d" else unit)
        known = cls.__dataclass_fields__
        other = {k: options.pop(k) for k in list(options) if k not in known}
        return cls(**options, other=other)


def in_domain(config, latitude, longitude):
    """Row and column numbers in the tracking domain, also if it crosses the date line."""
    if config.tracking_domain is None:
        return np.arange(latitude.size), np.arange(longitude.size)
    west, south, east, north = config.tracking_domain
    rows = np.flatnonzero((latitude >= south) & (latitude <= north))
    if west < east:
        return rows, np.flatnonzero((longitude >= west) & (longitude <= east))
    return rows, np.r_[np.flatnonzero(longitude > west), np.flatnonzero(longitude < east)]


def day_file(config, day):
    return f"{config.preprocessed_data_folder}/{day}_fluxes_storages.nc"


def read_coordinates(config):
    day = config.tracking_start_date.astype("datetime64[D]")
    with xr.open_dataset(day_file(config, day)) as ds:
        lat, lon = ds.latitude.values, ds.longitude.values
    rows, columns = in_domain(config, lat, lon)
    return lat[rows], lon[columns]


def read_weather(config, start, end, dtype="float32") -> Weather:
    """Preprocessed data at all input times from start to end (both included).

    s0 holds the moisture at these times; s1 is filled in by the interpolation in time.
    """
    times = np.arange(start, end + config.input_frequency, config.input_frequency)
    days = times.astype("datetime64[D]")
    parts = []
    for day in np.unique(days):
        with xr.open_dataset(day_file(config, day), cache=False) as ds:
            rows, columns = in_domain(config, ds.latitude.values, ds.longitude.values)
            numbers = ds.indexes["time"].get_indexer(times[days == day])
            if (numbers < 0).any():
                raise ValueError(f"Not all input times between {start} and {end} in {day}")
            first, last = numbers[0], numbers[-1] + 1

            def load(name):
                data = ds[name][first:last].values[numbers - first]
                if config.tracking_domain is not None:
                    data = data[:, rows][:, :, columns]
                return data.astype(dtype)

            layers = {x: np.stack([load(f"{x}_upper"), load(f"{x}_lower")], 1) for x in ("s", "fx", "fy")}
            parts.append([layers["s"], layers["fx"], layers["fy"], load("precip"), load("evap")])
    s, fx, fy, precip, evap = (np.concatenate(x) for x in zip(*parts))
    return Weather(s, s, fx, fy, precip, evap)


def read_region(config, latitude, longitude):
    """The tagging region on the grid of the model: [latitude, longitude]."""
    region = config.tagging_region
    if isinstance(region, list):
        west, south, east, north = region
        in_lon = (longitude >= west) & (longitude <= east)
        if west > east:
            in_lon = (longitude >= west) | (longitude <= east)
        in_lat = (latitude >= south) & (latitude <= north)
        return (in_lat[:, None] & in_lon).astype("float64")
    if region.endswith(".shp"):
        import regionmask
        import shapefile
        from shapely.geometry import shape

        shapes = [shape(s.__geo_interface__) for s in shapefile.Reader(region).shapes()]
        mask = regionmask.Regions(shapes).mask(longitude, latitude)
        return mask.notnull().values.astype("float64")
    da = xr.open_dataarray(region)
    if "time" in da.dims:
        raise NotImplementedError("Tagging regions that change in time")
    return da.sel(latitude=latitude, longitude=longitude).values.astype("float64")


def output_file(config, time):
    mode = "backtrack" if config.tracking_direction == "backward" else "forwardtrack"
    return Path(config.output_folder) / f"{mode}_{np.datetime_as_string(time, 'm').replace(':', '-')}.nc"


def write_output(config, time, latitude, longitude, fields, attrs):
    Path(config.output_folder).mkdir(parents=True, exist_ok=True)
    ds = xr.Dataset(
        {
            name: (("time", "latitude", "longitude"), np.asarray(x)[None], {"units": "kg m-2"})
            for name, x in fields.items()
        },
        coords={"time": [time.astype("datetime64[ns]")], "latitude": latitude, "longitude": longitude},
        attrs=attrs,
    )
    encoding = {name: {"zlib": True, "complevel": 4, "dtype": "float32"} for name in fields}
    ds.to_netcdf(output_file(config, time), encoding=encoding)
