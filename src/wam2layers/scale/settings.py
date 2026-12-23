"""Read the YAML config of WAM2layers, with an optional extra section for this package.

    scale:
      source: arco             # era5 (default: files, as in main), arco, or a folder:
      # source: {cloud: data/era5-1p5deg}     a copy of ARCO-ERA5 or WeatherBench 2
      # source: {cmip: data/cmip/r2i1p1f3}    one member of a climate model ensemble
      keepbits: 12             # round the two-layer data, to save space (default: don't)
      tracers:                 # default: one, from the tagging settings
        rhine: {region: [4, 49, 9, 52]}
        po: {region: po.nc, start: "2021-07-13T00:00", end: "2021-07-15T00:00"}

`main` ignores this section, so the same file works for both.
"""

from pathlib import Path

import numpy as np
import xarray as xr
import yaml

from wam2layers.config import Config
from wam2layers.scale import clock, prepare, sources
from wam2layers.scale.store import Region, Store
from wam2layers.scale.track import Run, Tracer


class Settings:
    def __init__(self, config_file):
        self.file = str(config_file)
        self.config = Config.from_yaml(config_file)
        extra = yaml.safe_load(Path(config_file).read_text()).get("scale", {})
        self.extra = extra
        c = self.config
        self.store_path = Path(c.preprocessed_data_folder) / "two_layers.zarr"
        self.folder = Path(c.output_folder)
        source = extra.get("source", "era5")
        levels = c.levels if isinstance(c.levels, list) else None
        if source == "era5":
            self.source = sources.FileERA5, (self.file,)
        elif source == "arco":
            self.source = sources.CloudERA5, (sources.ARCO, levels)
        elif "cloud" in source:
            self.source = sources.CloudERA5, (source["cloud"], levels)
        elif "cmip" in source:
            self.source = sources.CMIP, (source["cmip"],)
        else:
            raise ValueError(f"unknown source: {source}")

    def prepare(self, workers=1, log=print):
        c = self.config
        return prepare.prepare(
            self.store_path, *self.source,
            first=clock.from_cftime(c.preprocess_start_date),
            last=clock.from_cftime(c.preprocess_end_date),
            workers=workers, keepbits=self.extra.get("keepbits"), log=log,
            boundary=(c.pressure_boundary_factor, c.pressure_boundary_offset),
        )  # fmt: skip

    def store(self):
        store = Store(self.store_path)
        if self.config.tracking_domain is None:
            return store
        return Region(store, *self.config.tracking_domain)

    def run(self, store, like_main=False) -> Run:
        c = self.config
        default = {"tracer": {"region": c.tagging_region}}
        tracers = []
        for name, t in (self.extra.get("tracers") or default).items():
            start = clock.from_cftime(c.tagging_start_date)
            end = clock.from_cftime(c.tagging_end_date)
            if "start" in t:
                start = clock.seconds(t["start"], c.calendar)
            if "end" in t:
                end = clock.seconds(t["end"], c.calendar)
            tracers.append(Tracer(name, mask(t["region"], store), start, end))
        return Run(
            direction=c.tracking_direction,
            start=clock.from_cftime(c.tracking_start_date),
            end=clock.from_cftime(c.tracking_end_date),
            timestep=c.timestep,
            output_every=clock.length(c.output_frequency),
            tracers=tracers,
            kvf=c.kvf,
            like_main=like_main,
            save_state=like_main,
        )


def mask(region, store) -> np.ndarray:
    """Mask on the grid of the store, from a box [west, south, east, north] or a file."""
    lat, lon = store.lat, store.lon
    if isinstance(region, (str, Path)):
        if str(region).endswith(".shp"):
            from wam2layers.utils.shapefile_mask import create_mask

            grid = xr.Dataset(coords={"latitude": lat, "longitude": lon})
            values = create_mask(grid, Path(region)).values
        else:
            da = xr.open_dataarray(region)
            if da.ndim != 2:
                raise ValueError("masks that change in time are not supported here")
            # fails if the grids are not the same, instead of taking a wrong region
            da = da.sel(latitude=lat, longitude=lon, method="nearest", tolerance=1e-3)
            values = da.values
    else:
        west, south, east, north = region
        y = (lat >= south) & (lat <= north)
        x = (lon >= west) & (lon <= east)
        if west > east:
            x = (lon >= west) | (lon <= east)
        values = y[:, None] & x[None, :]
    values = np.nan_to_num(np.asarray(values, "f4"))
    if not values.any():
        raise ValueError(f"no grid cells in the tagging region {region}")
    return values
