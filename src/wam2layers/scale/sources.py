"""Raw data. Every source has a grid, regular times, and `read(index)`.

`read` returns what `layers.two_layers` needs for one time, as numpy arrays with latitude
decreasing and longitude from -180 to 180. Each source is opened again in every worker
process, so it should be quick to make and small to send: only its arguments are sent.
"""

from pathlib import Path

import numpy as np
import zarr

from wam2layers.scale import clock

WATER = 1000.0  # kg/m3
LATENT_HEAT = 2.45e6  # J/kg, as in main

ARCO = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
WEATHERBENCH = "gs://weatherbench2/datasets/era5/"


class ChunkedVariable:
    """One variable of a Zarr store, that keeps the last chunk it read.

    Stores for climate models have months of data in one chunk. Reading them one time at
    a time would decompress the same chunk again and again.
    """

    def __init__(self, array):
        self.array = array
        self.last = (None, None)

    def __getitem__(self, index):
        size = self.array.chunks[0]
        number = index // size
        if self.last[0] != number:
            self.last = (None, None)  # free the memory first
            chunk = self.array[number * size : (number + 1) * size]
            self.last = (number, chunk)
        return self.last[1][index - number * size]


def open_group(path):
    """Open a Zarr store on disk or in a public bucket. Without Dask: a graph with a task
    for each of the 1.3 million times of ARCO-ERA5 needs more memory than the data."""
    path = str(path)
    if path.startswith("gs://"):
        options = {"token": "anon"}
        return zarr.open_group(path, mode="r", storage_options=options)
    return zarr.open_group(path, mode="r")


class CloudERA5:
    """ERA5 on pressure levels from ARCO-ERA5 or WeatherBench 2, or a local copy.

    dewpoint: False to use the humidity of the lowest level at the surface. The dewpoint
        in the 5.6 degree data of WeatherBench 2 has nothing but missing values.
    """

    def __init__(self, path=ARCO, levels=None, dewpoint=True):
        self.dewpoint = dewpoint
        self.path, self.levels = str(path), levels
        self.group = open_group(path)
        lat, lon = self.group["latitude"][:], self.group["longitude"][:]
        self.tidy = Tidy(lat, lon)
        self.lat, self.lon = self.tidy.lat, self.tidy.lon
        time = self.group["time"]
        self.calendar = "proleptic_gregorian"
        self.times = regular_times(time, self.calendar)
        self.step = int(self.times[1] - self.times[0])
        self.hpa = self.group["level"][:]
        self.keep = [
            i for i, p in enumerate(self.hpa) if levels is None or p in set(levels)
        ]
        self.variables = {}

    def variable(self, name, index):
        if name not in self.variables:
            self.variables[name] = ChunkedVariable(self.group[name])
        array = self.variables[name][index]
        if array.shape[-1] == len(self.lat):  # WeatherBench has (longitude, latitude)
            array = np.swapaxes(array, -1, -2)
        if not np.isfinite(array).all():
            raise ValueError(
                f"{name} has missing values at {clock.text(self.times[index], self.calendar)}"
                f" in {self.path}. In a partial copy, this time may not have been copied."
            )
        return array

    def read(self, index):
        get = lambda name: self.tidy(self.variable(name, index))  # noqa: E731
        raw = {}
        for short, name in [
            ("q", "specific_humidity"),
            ("u", "u_component_of_wind"),
            ("v", "v_component_of_wind"),
        ]:
            raw[short] = self.tidy(self.variable(name, index)[self.keep])
        raw["p"] = self.hpa[self.keep] * 100.0  # Pa, not integer
        raw["ps"] = get("surface_pressure").astype("f8")
        if self.dewpoint:
            raw["qs"] = humidity(get("2m_dewpoint_temperature"), raw["ps"])
        else:
            raw["qs"] = raw["q"][-1]
        raw["us"] = get("10m_u_component_of_wind")
        raw["vs"] = get("10m_v_component_of_wind")
        raw["tcw"] = get("total_column_water")
        hours = self.step // 3600
        rain_name = "total_precipitation" + (f"_{hours}hr" if hours > 1 else "")
        rain = get(rain_name) * (WATER / self.step)
        if "evaporation" in self.group:
            evaporation = -get("evaporation") * (WATER / self.step)
        else:
            evaporation = -get("mean_surface_latent_heat_flux") / LATENT_HEAT
        raw["precip"], raw["evap"] = rain_and_evaporation(rain, evaporation)
        return raw


class CMIP:
    """Daily data of one member of a CMIP6 model (tables day and CFday).

    path: folder with a Zarr store for each variable.
    Wind is often on another grid than humidity; it is interpolated to the latter. Below
    the surface there is no data; that is filled with the level above.
    """

    NAMES = ["hus", "ua", "va", "huss", "uas", "vas", "ps", "pr", "hfls"]

    def __init__(self, path):
        self.path = Path(path)
        self.groups = {n: open_group(self.path / n) for n in self.NAMES}
        main = self.groups["hus"]
        self.tidy = Tidy(main["lat"][:], main["lon"][:])
        self.lat, self.lon = self.tidy.lat, self.tidy.lon
        time = main["time"]
        self.calendar = time.attrs["calendar"]
        self.times = regular_times(time, self.calendar)
        for name, group in self.groups.items():
            times = regular_times(group["time"], self.calendar)
            assert np.array_equal(times, self.times), f"other times for {name}"
        self.step = int(self.times[1] - self.times[0])
        plev = main["plev"][:]
        self.down = np.argsort(plev)
        self.p = plev[self.down].astype("f8")
        self.variables = {n: ChunkedVariable(g[n]) for n, g in self.groups.items()}
        self.grids = {}
        for name, group in self.groups.items():
            grid = Tidy(group["lat"][:], group["lon"][:])
            self.grids[name] = grid, regridder(grid, self.tidy)

    def get(self, name, index):
        array = self.variables[name][index]
        missing = self.groups[name][name].attrs.get("missing_value", 1e20)
        array = np.where(np.abs(array) >= 0.99 * abs(missing), np.nan, array)
        if array.ndim == 3:
            array = array[self.down]
            for k in range(1, len(array)):  # below the surface: copy from above
                array[k] = np.where(np.isnan(array[k]), array[k - 1], array[k])
        tidy, regrid = self.grids[name]
        array = regrid(tidy(array))
        if not np.isfinite(array).all():
            raise ValueError(
                f"{name} has missing values at time {index} in {self.path}"
            )
        return array

    def read(self, index):
        raw = {
            short: self.get(name, index)
            for short, name in [("q", "hus"), ("u", "ua"), ("v", "va"), ("ps", "ps")]
            + [("qs", "huss"), ("us", "uas"), ("vs", "vas")]
        }
        raw["p"] = self.p
        raw["precip"], raw["evap"] = rain_and_evaporation(
            self.get("pr", index), self.get("hfls", index) / LATENT_HEAT
        )
        return raw


class FileERA5:
    """ERA5 files on this computer, as main reads them (with a config of main)."""

    def __init__(self, config_file):
        from wam2layers.config import Config
        from wam2layers.preprocessing import era5

        self.era5 = era5
        self.config = config = Config.from_yaml(config_file)
        self.calendar = config.calendar
        self.step = clock.length(config.input_frequency)
        first = clock.from_cftime(config.preprocess_start_date)
        last = clock.from_cftime(config.preprocess_end_date)
        self.times = np.arange(first, last + 1, self.step)
        name = "sp"
        grid = era5.load_data(name, config.preprocess_start_date, config)
        self.tidy = Tidy(grid.latitude.values, grid.longitude.values)
        self.lat, self.lon = self.tidy.lat, self.tidy.lon

    def read(self, index):
        date = clock.to_cftime(int(self.times[index]), self.calendar)
        data, _ = self.era5.get_input_data(date, self.config)
        order = ("level", "latitude", "longitude")
        raw = {
            name: self.tidy(da.transpose(*order[-da.ndim :]).values)
            for name, da in data.data_vars.items()
        }
        if "dp" not in raw:
            raw["p"] = data["level"].values.astype("f8")
        return raw

    @property
    def boundary(self):
        c = self.config
        if c.level_type == "pressure_levels":
            return c.pressure_boundary_factor, c.pressure_boundary_offset
        levels = range(1, 138) if c.levels in ("all", "All") else c.levels
        return sum(level <= c.level_layer_boundary for level in levels)


# Shared by the sources ----------------------------------------------------------------
class Tidy:
    """Turn fields so that latitude decreases and longitude runs from -180 to 180."""

    def __init__(self, lat, lon):
        self.flip = lat[1] > lat[0]
        shifted = (np.asarray(lon) + 180) % 360 - 180
        self.roll = int(np.argmin(shifted))
        self.lat = np.asarray(lat)[::-1] if self.flip else np.asarray(lat)
        self.lon = np.roll(shifted, -self.roll)
        assert (np.diff(self.lon) > 0).all(), "longitudes should be in order"

    def __call__(self, array):
        if self.flip:
            array = array[..., ::-1, :]
        if self.roll:
            array = np.roll(array, -self.roll, axis=-1)
        return array


def regridder(source, target):
    """Bilinear interpolation between two global grids of nearly the same size."""
    if np.array_equal(source.lat, target.lat) and np.array_equal(
        source.lon, target.lon
    ):
        return lambda array: array
    # np.interp needs increasing coordinates
    y = np.interp(-target.lat, -source.lat, np.arange(len(source.lat)))
    lon = np.concatenate([source.lon, source.lon[:1] + 360])
    x = np.interp((target.lon - lon[0]) % 360 + lon[0], lon, np.arange(len(lon)))
    y0 = np.minimum(y.astype(int), len(source.lat) - 2)
    x0 = x.astype(int) % len(source.lon)
    x1 = (x0 + 1) % len(source.lon)
    fy, fx = (y - y0)[:, None], x - x.astype(int)

    def regrid(array):
        rows = array[..., y0, :] * (1 - fy) + array[..., y0 + 1, :] * fy
        return (rows[..., x0] * (1 - fx) + rows[..., x1] * fx).astype("f4")

    return regrid


def regular_times(time, calendar):
    """Seconds since 1850 of a time axis, that may have 1.3 million values."""
    import cftime

    values, units = time[:], time.attrs["units"]
    unit = {"hours": 3600, "days": 86400, "seconds": 1}[units.split()[0]]
    start = clock.from_cftime(
        cftime.num2date(0, units, time.attrs.get("calendar", calendar))
    )
    return start + np.round(values.astype("f8") * unit).astype("i8")


def rain_and_evaporation(rain, evaporation):
    """Both positive. Dew (negative evaporation) counts as rain, as in main for ERA5."""
    dew = np.maximum(-evaporation, 0)
    return np.maximum(rain, 0) + dew, np.maximum(evaporation, 0)


def humidity(dewpoint, pressure):
    from wam2layers.preprocessing.utils import calculate_humidity

    return calculate_humidity(dewpoint, pressure)
