"""Get input data: an example, a download, ERA5 files, or your own xarray data."""

import tempfile
import time as clock
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen, urlretrieve

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import checks
from wam2layers.grid import FILES

G = 9.80665  # m s-2
UNITS = {name: units for name, (_, units) in checks.NEEDED.items()}
LONG_NAMES = {name: what for name, (what, _) in checks.NEEDED.items()}
ERA5 = "ERA5"
SERVER = "https://opendap.4tu.nl/thredds"
DATASET = "data2/djht/00f7fa45-899e-4573-ae23-234f6c5193d0/1"

# ------------------------------------------------------------------- examples and downloads


def example(name="eiffel"):
    """Small data that comes with the package: no download, no account.

    "eiffel": 1 to 14 July 2021 over the Atlantic and Europe, with the flood in the Eifel.
    ERA5, averaged to a grid of 1 degree, every 3 hours.
    """
    if name != "eiffel":
        raise ValueError(f"There is no example '{name}'. Choose 'eiffel'.")
    return xr.load_dataset(FILES / "example_eiffel.nc").drop_encoding()


def open_data(files):
    """Open data that was prepared before, also by version 3. Reads only what is needed.

    Arguments:
        files: a folder, or a path with a star, such as "layers/2021-*.nc"
    """
    path = Path(files).expanduser()
    pattern = path / "*.nc" if path.is_dir() else path
    found = sorted(pattern.parent.glob(pattern.name))
    if not found:
        raise FileNotFoundError(_nothing_at(pattern))
    return _open(found)


def _open(files):
    # By default netCDF keeps up to 16 MB for each variable of each open file. That is gigabytes
    # for a year of daily files, and useless, because we read everything only once.
    netCDF4.set_chunk_cache(2**20)
    data = xr.open_mfdataset(
        files,
        combine="nested",
        concat_dim="time",
        data_vars="minimal",
        coords="minimal",
        compat="override",
        combine_attrs="override",
    )
    bounds = [v for v in data.variables if str(v).endswith("_bnds")]
    return data.drop_vars([*bounds, "number", "expver"], errors="ignore")


def _nothing_at(pattern):
    folder = pattern.parent
    if not folder.exists():
        return f"There is no folder '{folder}' (looked in {Path.cwd()})."
    there = sorted(p.name for p in folder.iterdir())
    few = ", ".join(there[:5]) + (", ..." if len(there) > 5 else "")
    return f"No file matches '{pattern}'. The folder has {len(there)} files: {few or 'nothing'}"


def download_era5(folder, domain, start, end):
    """Download ERA5 that is prepared for this model already. You need no account.

    It covers 1941 to 2024, from 75 degrees south to 75 north, every hour, on a grid of
    0.5 degrees. A day for the North Atlantic and Europe takes 5 to 15 seconds and 5 MB. Days that
    are in the folder already are not downloaded again.

    Cite: Bakels et al. (2025), https://doi.org/10.4121/00f7fa45-899e-4573-ae23-234f6c5193d0.v1

    Arguments:
        folder: where to keep the files, one for each day
        domain: [west, south, east, north], from -180 to 180. Take it large: water travels
            thousands of kilometres
        start, end: first and last day, such as "2021-07-01"
    """
    west, south, east, north = domain
    if not (-180 <= west < east <= 180 and south < north):
        raise ValueError(
            f"I can't use the domain {list(domain)}. The order is [west, south, east, north], "
            "with longitudes from -180 to 180. Crossing the date line isn't possible here; use "
            "[-180, south, 180, north] instead."
        )
    days = pd.date_range(start, end, freq="1D")
    if not len(days) or days[0].year < 1941 or days[-1].year > 2024:
        raise ValueError(f"The data has 1941 to 2024; you asked for {start} to {end}.")
    folder = Path(folder).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    # The last day ends at midnight, which is the first hour of the next day
    for day, hours in [*((day, 24) for day in days), (days[-1] + pd.Timedelta("1D"), 1)]:
        path = folder / f"{day:%Y-%m-%d}{'T00' if hours == 1 else ''}.nc"
        files.append(path)
        if path.exists():
            with xr.open_dataset(path) as there:
                _same_domain(path, there, domain)
            continue
        print(f"{'' if len(files) > 1 else 'Downloading '}{day:%d %b}", end=" ", flush=True)
        ds = _download_day(day, domain, hours)
        ds.attrs["domain"] = [float(x) for x in domain]
        _write(ds, path)
        if hours == 1:
            print("done")
    return _open(files)


def _same_domain(path, there, domain):
    if not np.allclose(there.attrs.get("domain", domain), domain):
        raise ValueError(
            f"'{path}' was downloaded for another domain: {list(there.attrs['domain'])}. "
            "Use another folder."
        )


def _download_day(day, domain, hours=24):
    west, south, east, north = domain
    # The grid of the server: 75 to -75 and -180 to 179.5, every 0.5 degrees
    lat, lon = 75 - 0.5 * np.arange(301), -180 + 0.5 * np.arange(720)
    j = np.flatnonzero((lat >= south) & (lat <= north))
    i = np.flatnonzero((lon >= west) & (lon <= east))
    if len(j) < 3 or len(i) < 3:
        raise ValueError(f"The domain {list(domain)} is too small, or outside 75 S to 75 N.")
    dims = ("time", "latitude", "longitude")
    ds = xr.Dataset(
        coords={
            "time": pd.date_range(day, periods=hours, freq="1h"),
            "latitude": lat[j],
            "longitude": lon[i],
        },
        attrs={
            "source": "ERA5, prepared for WAM2layers by Bakels et al. (2025)",
            "references": "doi:10.4121/00f7fa45-899e-4573-ae23-234f6c5193d0.v1 doi:10.1002/qj.3803",
        },
    )
    file = f"{day:%Y-%m-%d}_fluxes_storages.nc"
    try:  # only the domain
        part = f"[0:{hours - 1}][{j[0]}:{j[-1]}][{i[0]}:{i[-1]}]"
        shape = tuple(ds.sizes[dim] for dim in dims)
        for name in checks.NEEDED:
            url = f"{SERVER}/dodsC/{DATASET}/{file}.dods?{quote(f'{name}.{name}{part}')}"
            ds[name] = dims, _retry(lambda url=url: _read_opendap(url, shape), times=3)
    except ConnectionError:
        print("(the quick way failed: getting the whole world, 120 MB)", end=" ", flush=True)
        with tempfile.TemporaryDirectory() as folder:
            world = f"{folder}/{file}"
            _retry(lambda: urlretrieve(f"{SERVER}/fileServer/{DATASET}/{file}", world))
            with xr.open_dataset(world) as there:
                cut = there[list(checks.NEEDED)].isel(time=slice(hours), latitude=j, longitude=i)
                for name in checks.NEEDED:
                    ds[name] = dims, cut[name].transpose(*dims).values
    for name in checks.NEEDED:
        ds[name].attrs = {"long_name": LONG_NAMES[name], "units": UNITS[name]}
    return ds


def _read_opendap(url, shape):
    """Read one array from an OPeNDAP server.

    xarray can do this too, but the server regularly sends an empty answer. Here we can
    see that and ask again; the netCDF library gives an unclear error, and keeps failing.
    """
    with urlopen(url, timeout=60) as answer:
        content = answer.read()
    _, _, numbers = content.partition(b"\nData:\n")
    if len(numbers) != 8 + 4 * np.prod(shape):  # the size (twice), and the numbers
        raise OSError("the answer of the server was not complete")
    values = np.frombuffer(numbers[8:], ">f4").reshape(shape).astype("float32")
    if not np.isfinite(values).all():
        raise OSError("the server sent missing values")
    return values


def _retry(action, times=5):
    for attempt in range(times):
        try:
            return action()
        except OSError as error:
            if attempt == times - 1:
                raise ConnectionError(
                    "The server of 4TU.ResearchData doesn't answer well. Check your internet "
                    "connection, or run this again later: the days that you have are kept. "
                    f"(Tried {times} times; the last message was: {error})"
                ) from error
            clock.sleep(2**attempt)


# ------------------------------------------------------------------------------ ERA5 files


def prepare_era5(folder, save_to=None, levels=None):
    """Turn ERA5 files, as downloaded from the Climate Data Store, into two layers.

    The files are recognised by the variables in them, not by their names. Needed: q, u and v on
    model levels or pressure levels, and tp, e and sp. With pressure levels also d2m, u10
    and v10. If tcw is there, the total amount of water is scaled to it.

    Arguments:
        folder: folder with netCDF files, or a path with a star
        save_to: folder for the result, one file for each day. Days that are there already
            are not done again. Default: keep the result in memory
        levels: use these levels only. Default: all levels in the files
    """
    path = Path(folder).expanduser()
    pattern = path / "*.nc" if path.is_dir() else path
    raw = _open_by_variable(sorted(pattern.parent.glob(pattern.name)), pattern)
    if levels is not None:
        raw = raw.sel(level=levels)
    interval = float(np.diff(raw.time.values[:2])[0] / np.timedelta64(1, "s"))
    on_model_levels = float(raw.level.max()) <= 137 and raw.level.attrs.get("units") not in (
        "hPa",
        "millibars",
        "Pa",
    )

    # A few hours at a time, so that a large grid fits in the memory as well
    hours = max(
        1, int(4e6 // (raw.sizes["level"] * raw.sizes["latitude"] * raw.sizes["longitude"]))
    )
    prepared = []
    print("Preparing", end=" ")
    for day, times in raw.time.groupby(raw.time.dt.strftime("%Y-%m-%d")):
        file = Path(save_to).expanduser() / f"{day}.nc" if save_to else None
        if file and file.exists():
            continue
        print(day, end=" ", flush=True)
        today = raw.sel(time=times.values)
        if today.nbytes < 1e9:
            today.load(scheduler="synchronous")  # faster than reading a few hours at a time
        blocks = [today.isel(time=slice(i, i + hours)) for i in range(0, times.size, hours)]
        ds = xr.concat([_era5_layers(b, interval, on_model_levels) for b in blocks], "time")
        if file:
            file.parent.mkdir(parents=True, exist_ok=True)
            _write(ds, file)
        else:
            prepared.append(ds)
    print("done")
    return open_data(save_to) if save_to else xr.concat(prepared, "time")


def _era5_layers(raw, interval, on_model_levels):
    now = raw.load(scheduler="synchronous")
    per_second = 1000 / interval  # from metres in one time step to kg m-2 s-1
    surface = {}
    if not on_model_levels:
        surface = {
            "q_surface": humidity(now.d2m, now.sp),
            "u_surface": now.u10,
            "v_surface": now.v10,
        }
    ds = two_layers(
        q=now.q,
        u=now.u,
        v=now.v,
        surface_pressure=now.sp,
        precip=now.tp * per_second,
        evap=-now.e * per_second,
        total_water=now.get("tcw"),
        era5_model_levels=on_model_levels,
        source=ERA5,
        check=False,
        **surface,
    )
    ds.attrs["references"] = "doi:10.1002/qj.3803"
    for name, field in ds.data_vars.items():
        field.attrs["units"] = UNITS[name]
    return ds


def _open_by_variable(files, pattern):
    if not files:
        raise FileNotFoundError(_nothing_at(pattern))
    wanted = ["q", "u", "v", "tp", "e", "sp", "tcw", "d2m", "u10", "v10"]
    by_variable = {}
    for file in files:
        with xr.open_dataset(file, decode_times=False) as ds:
            for name in set(wanted) & set(ds.data_vars):
                by_variable.setdefault(name, []).append(file)
    needed = {"q", "u", "v", "tp", "e", "sp"}
    if missing := needed - set(by_variable):
        raise checks.DataError(
            f"The files in '{pattern}' have no {', '.join(sorted(missing))}. Needed are "
            f"{', '.join(sorted(needed))}, and d2m, u10 and v10 with pressure levels. "
            f"Found: {', '.join(sorted(by_variable)) or 'none of these'}."
        )
    parts = []
    for name, paths in by_variable.items():
        part = xr.open_mfdataset(
            paths,
            combine="by_coords",
            data_vars="minimal",
            chunks={},
            preprocess=lambda ds, name=name: _tidy(ds[[name]]),
        )
        parts.append(part)
    return xr.merge(parts, join="inner", compat="override", combine_attrs="drop")


def _tidy(ds):
    ds = checks.standard_names(ds)
    return ds.drop_vars([v for v in ("number", "expver") if v in ds.coords])


def humidity(dewpoint, pressure):
    """Specific humidity (kg/kg) from dew point (K) and pressure (Pa).

    Equations 7.4 and 7.5 of the IFS documentation, part IV (cycle 47r3).
    """
    ratio = 287.0597 / 461.5250
    vapour = 611.21 * np.exp(17.502 * (dewpoint - 273.15) / (dewpoint - 32.19))
    return ratio * vapour / (pressure - (1 - ratio) * vapour)


# ----------------------------------------------------------------------------- two layers


def two_layers(
    q, u, v, surface_pressure, precip, evap, total_water=None,
    q_surface=None, u_surface=None, v_surface=None,
    era5_model_levels=False, source="unknown", check=True,
):  # fmt: skip
    """Add up wind and humidity on levels to two layers of air.

    All arguments are DataArrays with dimensions time, latitude and longitude, and level for q,
    u and v.

    Arguments:
        q: specific humidity (kg/kg)
        u, v: eastward and northward wind (m/s)
        surface_pressure: in Pa
        precip, evap: in kg m-2 s-1, evaporation positive upward. Dew (negative
            evaporation) is added to the precipitation
        total_water: total column water (kg m-2), if you want to scale the result to it
        q_surface, u_surface, v_surface: values at the surface. Default: those of the
            lowest pressure level above the surface
        era5_model_levels: the levels are numbers of ERA5 model levels, not pressures
        source: name of the data, for the methods section
    """
    q, u, v, ps, precip, evap = (
        checks.standard_names(a.rename("a").to_dataset())["a"]
        for a in (q, u, v, surface_pressure, precip, evap)
    )
    for name, a in dict(q=q, u=u, v=v).items():
        if "level" not in a.dims:
            raise checks.DataError(
                f"{name} should have a dimension 'level', but has {a.dims}. Rename it."
            )
    if float(ps.max()) < 20000:
        raise checks.DataError(
            f"The surface pressure is at most {float(ps.max()):.4g}, so it seems to be in hPa. "
            "The model wants Pa: multiply by 100."
        )
    layout = ("time", "level", "latitude", "longitude")
    q, u, v = (a.transpose(*layout) for a in (q, u, v))
    if era5_model_levels:
        q, u, v = q.values, u.values, v.values
        dp = _model_level_thickness(ps, level := a.level.values)
        lower = (level > 111)[None, :, None, None]
    else:
        surface = [q_surface, u_surface, v_surface]
        pressure = _in_pascal(a.level)
        q, u, v, dp, lower = _pressure_layers(q, u, v, pressure, ps, surface)

    water = q * dp / G
    if total_water is not None:
        water *= total_water.values[:, None] / water.sum(axis=1, keepdims=True)

    fields = {}
    for name, part in (("upper", ~lower), ("lower", lower)):
        fields[f"s_{name}"] = (water * part).sum(axis=1)
        fields[f"fx_{name}"] = (u * water * part).sum(axis=1)
        fields[f"fy_{name}"] = (v * water * part).sum(axis=1)
    dew = np.maximum(-evap, 0)
    fields["precip"] = np.maximum(precip, 0).values + dew.values
    fields["evap"] = np.maximum(evap, 0).values

    dims = ("time", "latitude", "longitude")
    given = {"precip": precip, "evap": evap}
    ds = xr.Dataset(
        {
            name: (dims, values.astype("float32"), {
                "long_name": LONG_NAMES[name],
                # What the user says about units, so that the check can complain
                "units": given[name].attrs.get("units", UNITS[name]) if name in given
                else UNITS[name]})
            for name, values in fields.items()
        },
        coords={dim: ps[dim] for dim in dims},
        attrs={"source": source},
    )  # fmt: skip
    return checks.check_data(_longitude_from_minus_180(ds), check, enough_times=False)


def _longitude_from_minus_180(ds):
    """Data that ends at 360 is split at the date line instead of at Greenwich."""
    if float(ds.longitude.max()) > 180 and ds.longitude.values[0] < 1:
        ds = ds.assign_coords(longitude=(ds.longitude + 180) % 360 - 180).sortby("longitude")
    return ds


def _in_pascal(level):
    values = level.values.astype("float64")  # integers would cut off the surface pressure
    return values * 100 if values.max() < 2000 else values


def _model_level_thickness(ps, levels):
    """Pressure difference over each ERA5 model level, also if some levels are skipped."""
    table = pd.read_csv(FILES / "era5_model_levels.csv")
    edges = []
    for column in (table["a [Pa]"].values, table["b"].values):
        middle = ((column[1:] + column[:-1]) / 2)[levels.astype(int) - 1]
        between = (middle[1:] + middle[:-1]) / 2
        edges.append(np.concatenate([column[:1], between, column[-1:]]))
    a, b = (e[None, :, None, None] for e in edges)
    return np.diff(a + b * ps.values[:, None], axis=1)


def _pressure_layers(q, u, v, pressure, ps, surface):
    """Values halfway between the pressure levels, and which of them are in the lower layer.

    We add the top of the atmosphere, the surface, and the boundary between the two layers
    as levels, sort all by pressure, and leave out what is below the surface. The boundary is
    where ERA5 model level 111 would be.
    """
    ps = ps.values.astype("float64")
    fields = [q.values, u.values, v.values]
    shape = fields[0].shape
    p = np.broadcast_to(pressure[None, :, None, None], shape)
    above = np.where(p < ps[:, None], p, -1)
    lowest = above.argmax(axis=1)[:, None]  # lowest level above the surface
    highest = int(pressure.argmin())
    boundary = 0.72878581 * ps + 7438.803223

    order = np.argsort(p_all := np.concatenate([np.zeros_like(p[:, :1]), p, ps[:, None]], 1), 1)
    p_all = np.take_along_axis(p_all, order, 1)
    # The first level below the boundary: between this one and the one above it we interpolate
    below = (p_all < boundary[:, None]).sum(axis=1)[:, None]
    p1, p2 = (np.take_along_axis(p_all, below - k, 1) for k in (1, 0))
    weight = (boundary[:, None] - p1) / (p2 - p1)
    p_new = np.sort(np.concatenate([p_all, boundary[:, None]], 1), 1)

    out = []
    for field, at_surface, at_top in zip(fields, surface, (0, None, None)):
        top = field[:, highest : highest + 1] * (1 if at_top is None else 0)
        if at_surface is None:
            bottom = np.take_along_axis(field, lowest, 1)
        else:
            bottom = at_surface.values[:, None]
        f = np.take_along_axis(np.concatenate([top, field, bottom], 1), order, 1)
        f1, f2 = (np.take_along_axis(f, below - k, 1) for k in (1, 0))
        middle = f1 + weight * (f2 - f1)
        # Insert it at the right place
        index = np.arange(f.shape[1] + 1)[None, :, None, None]
        padded = np.concatenate([f, f[:, -1:]], 1)
        shifted = np.concatenate([f[:, :1], f], 1)
        f = np.where(index < below, padded, np.where(index == below, middle, shifted))
        out.append((f[:, 1:] + f[:, :-1]) / 2)
    middle = (p_new[:, 1:] + p_new[:, :-1]) / 2
    dp = np.diff(p_new, axis=1) * (middle < ps[:, None])
    return *out, dp, middle >= boundary[:, None]


def _write(ds, path):
    """Under another name first, so that a file with the real name is always complete."""
    unfinished = path.with_suffix(".unfinished")
    ds.to_netcdf(unfinished, encoding={v: {"zlib": True, "complevel": 4} for v in ds.data_vars})
    unfinished.rename(path)
