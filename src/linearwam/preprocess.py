"""From ERA5 data on many levels to the two layers of the model, one day at a time.

The integration is a pure function of the ERA5 fields, so results can also be
differentiated with respect to humidity and wind on the original levels.
"""

from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

G = 9.80665  # m/s2


def level_edges(levels):
    """The a and b that give the pressure (a + b * surface pressure) between the levels."""
    table = np.genfromtxt(Path(__file__).parent / "era5_levels.csv", delimiter=",",
                          skip_header=1, usecols=(1, 2))
    if isinstance(levels, str):
        return table.T
    middle = ((table[1:] + table[:-1]) / 2)[np.asarray(levels) - 1]
    return np.concatenate([table[:1], (middle[1:] + middle[:-1]) / 2, table[-1:]]).T


def two_layers(q, u, v, dp, is_lower, tcw=None):
    """Integrate over the levels (first dimension). Returns moisture and two fluxes."""
    water = q * dp / G
    if tcw is not None:  # include liquid water and ice, distributed like the vapour
        water = water * (tcw / water.sum(0))
    layers = jnp.stack([~is_lower, is_lower])
    return tuple((x * layers).sum(1) for x in (water, u * water, v * water))


@partial(jax.jit, static_argnames="boundary")
def from_model_levels(q, u, v, ps, tcw, edges, levels, boundary):
    p = edges[0][:, None, None] + edges[1][:, None, None] * ps
    is_lower = jnp.broadcast_to((levels > boundary)[:, None, None], q.shape)
    return two_layers(q, u, v, jnp.diff(p, axis=0), is_lower, tcw)


@jax.jit
def from_pressure_levels(q, u, v, ps, tcw, surface, levels, factor, offset):
    """Pressure levels (Pa), extended with the surface and the top of the atmosphere.

    A level is added at the boundary between the layers, so that it is exact.
    """
    shape = (1, *ps.shape)
    boundary = factor * ps + offset
    top = jnp.argmin(levels)
    p = jnp.concatenate([
        jnp.zeros(shape), ps[None], jnp.broadcast_to(levels[:, None, None], q.shape)
    ])
    q = jnp.concatenate([jnp.zeros(shape), surface[0][None], q])
    u = jnp.concatenate([u[top][None], surface[1][None], u])
    v = jnp.concatenate([v[top][None], surface[2][None], v])

    def add_and_sort(p, *profiles):  # for one column
        order = jnp.argsort(p)
        p, profiles = p[order], [x[order] for x in profiles]
        return p, profiles

    def column(p, q, u, v, pb):
        p, x = add_and_sort(p, q, u, v)
        x = [jnp.append(y, jnp.interp(pb, p, y)) for y in x]
        return add_and_sort(jnp.append(p, pb), *x)

    for _ in range(2):  # for all latitudes and longitudes
        column = jax.vmap(column, in_axes=-1, out_axes=-1)
    p, (q, u, v) = column(p, q, u, v, boundary)
    middle = lambda x: (x[1:] + x[:-1]) / 2
    dp = jnp.where(middle(p) < ps, jnp.diff(p, axis=0), 0)  # nothing below the surface
    return two_layers(middle(q), middle(u), middle(v), dp, middle(p) >= boundary, tcw)


def rain_and_evaporation(tp, e, seconds):
    """Accumulated amounts (m) to positive fluxes (kg/m2/s). Dew counts as rain."""
    precip = np.maximum(tp, 0) + np.maximum(e, 0)
    return 1000 * precip / seconds, 1000 * np.maximum(-e, 0) / seconds


def preprocess_day(config, day, hours):
    """Read ERA5 for one day, and write one file with fluxes and storages."""
    date = day.astype(object)

    def open_variable(name, levtype=""):
        path = config.filename_template.format(
            year=date.year, month=date.month, day=date.day, hour=0, minute=0,
            levtype=levtype, variable=name)
        if not Path(path).exists():
            return None
        da = xr.open_dataarray(path, cache=False)
        names = {"valid_time": "time", "model_level": "level", "pressure_level": "level", "lev": "level"}
        return da.rename({k: v for k, v in names.items() if k in da.dims}).sel(time=hours)

    on_model_levels = config.level_type == "model_levels"
    files = {x: open_variable(x, "_ml" if on_model_levels else "_pl") for x in "quv"}
    if isinstance(config.levels, list):
        files = {x: da.sel(level=config.levels) for x, da in files.items()}
    names = ["sp", "tp", "e", "tcw"] + ([] if on_model_levels else ["d2m", "u10", "v10"])
    surface = {x: open_variable(x) for x in names}
    surface = {x: None if da is None else da.values for x, da in surface.items()}
    # Level numbers; pressures in Pa. As floats: ERA5 stores them as integers
    levels = files["q"].level.values.astype("float64") * (1 if on_model_levels else 100)

    results = []
    for i in range(len(hours)):
        q, u, v = (jnp.asarray(files[x][i].values, "float64") for x in "quv")
        ps = jnp.asarray(surface["sp"][i], "float64")
        tcw = None if surface["tcw"] is None else surface["tcw"][i]
        if on_model_levels:
            out = from_model_levels(q, u, v, ps, tcw, level_edges(config.levels),
                                    levels, config.level_layer_boundary)
        else:
            near_surface = (humidity(surface["d2m"][i], ps), surface["u10"][i], surface["v10"][i])
            out = from_pressure_levels(q, u, v, ps, tcw, near_surface, levels,
                                       config.pressure_boundary_factor, config.pressure_boundary_offset)
        results.append([np.asarray(x, "float32") for x in out])
    layers = {k: np.stack(x) for k, x in zip(("s", "fx", "fy"), zip(*results))}
    seconds = config.input_frequency / np.timedelta64(1, "s")
    precip, evap = rain_and_evaporation(surface["tp"], surface["e"], seconds)

    dims = ("time", "latitude", "longitude")
    ds = xr.Dataset(
        {f"{k}_{layer}": (dims, x[:, i], {"units": "kg m-2" if k == "s" else "kg m-1 s-1"})
         for k, x in layers.items() for i, layer in enumerate(("upper", "lower"))}
        | {"precip": (dims, precip.astype("float32"), {"units": "kg m-2 s-1"}),
           "evap": (dims, evap.astype("float32"), {"units": "kg m-2 s-1"})},
        coords={x: files["q"][x].values for x in dims},
        attrs={"title": "ERA5 data in two layers", "source": "ECMWF Reanalysis v5 (ERA5)"},
    )
    ds["longitude"] = (ds.longitude + 180) % 360 - 180
    ds = ds.sortby("longitude")
    chunks = (1, ds.latitude.size, ds.longitude.size)
    encoding = {x: {"zlib": True, "complevel": 1, "shuffle": True, "chunksizes": chunks} for x in ds.data_vars}
    folder = Path(config.preprocessed_data_folder)
    folder.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(folder / f"{day}_fluxes_storages.nc", encoding=encoding)


def humidity(dewpoint, pressure):
    """Specific humidity (kg/kg) from the dew point (K), after the ECMWF documentation."""
    ratio = 287.0597 / 461.5250
    vapour = 611.21 * np.exp(17.502 * (dewpoint - 273.15) / (dewpoint - 32.19))
    return ratio * vapour / (pressure - (1 - ratio) * vapour)


def preprocess(config):
    end = config.preprocess_end_date
    times = np.arange(config.preprocess_start_date, end + np.timedelta64(1, "s"), config.input_frequency)
    days = times.astype("datetime64[D]")
    for day in np.unique(days):
        preprocess_day(config, day, times[days == day].astype("datetime64[ns]"))
