"""Two-layer data on disk: one Zarr array (time, field, lat, lon).

One file holds all fields for one or more whole time steps, a *piece*. That is what the
tracking reads and what the preprocessing makes in one go, so:
- workers never write to the same file, and need no coordination;
- a piece is either there or not: Zarr writes to a temporary name and renames it;
- "continue after a crash" is "make the pieces that are not there".

Zarr returns the fill value for a missing file, *without an error*. With the usual fill
value of 0 a lost file looks like a dry atmosphere without wind. The fill value here is
NaN, which never is valid data, and `read` refuses it. Every field also has a checksum
(crc32c), so a damaged file gives an error as well.
"""

import json
from pathlib import Path

import numpy as np
import xarray as xr
import zarr
from zarr.codecs import BloscCodec, Crc32cCodec

from wam2layers.scale import clock
from wam2layers.scale.kernel import FIELDS

MB_PER_FILE = 32  # before compression


class MissingData(Exception):
    pass


class Store:
    """Two-layer data in a folder."""

    def __init__(self, path):
        self.path = Path(path)
        self.group = zarr.open_group(self.path, mode="r+")
        self.data = self.group["data"]
        self.lat = self.group["latitude"][:]
        self.lon = self.group["longitude"][:]
        self.calendar = self.group["time"].attrs["calendar"]
        self.start = int(self.group["time"][0])
        self.n, _, self.ny, self.nx = self.data.shape
        self.step = self.data.attrs["seconds_per_step"]
        self.per_piece = self.data.shards[0]
        self.keepbits = self.data.attrs["keepbits"]
        self.identity = [dict(self.data.attrs), self.start, self.data.shape]

    @classmethod
    def create(cls, path, lat, lon, times, calendar, settings=None, keepbits=None,
               per_piece=None):  # fmt: skip
        """Make an empty store, or open the existing one if it has the same settings.

        keepbits: round to this many binary digits, to save space (None: keep all 23)
        """
        path = Path(path)
        steps = np.unique(np.diff(times))
        assert len(steps) == 1, "times should be regular"
        shape = (len(times), len(FIELDS), len(lat), len(lon))
        size = np.prod(shape[1:]) * 4 / 1e6
        per_piece = per_piece or int(max(1, min(MB_PER_FILE // size, len(times), 240)))
        attrs = {
            "fields": FIELDS,
            "seconds_per_step": int(steps[0]),
            "keepbits": keepbits,
            "settings": json.dumps(settings or {}, sort_keys=True, default=str),
        }
        if path.exists():
            store = cls(path)
            same = dict(store.data.attrs) == attrs and store.data.shape == shape
            if not same or store.start != times[0] or store.calendar != calendar:
                raise ValueError(
                    f"{path} exists, with other settings. Choose another folder, or "
                    "delete it if you don't need it."
                )
            return store

        # Build it under another name, so that a crash here leaves nothing half done
        partial = path.with_name(path.name + ".partial")
        group = zarr.open_group(partial, mode="w")
        coords = {
            "latitude": (np.asarray(lat), {"units": "degrees_north"}),
            "longitude": (np.asarray(lon), {"units": "degrees_east"}),
            "time": (np.asarray(times), {"units": clock.EPOCH, "calendar": calendar}),
            "field": (np.asarray(FIELDS), {}),
        }
        for name, (values, extra) in coords.items():
            if values.dtype.kind == "U":
                values = values.astype("U8")
            group.create_array(name, data=values, dimension_names=[name]).attrs.update(
                extra
            )
        # A file has whole pieces, so the last one may stick out
        group.create_array(
            "data",
            shape=shape,
            dtype="f4",
            chunks=(1, 1, len(lat), len(lon)),
            shards=(per_piece, len(FIELDS), len(lat), len(lon)),
            compressors=[
                BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle", typesize=4),
                Crc32cCodec(),
            ],
            fill_value=float("nan"),
            dimension_names=["time", "field", "latitude", "longitude"],
            attributes=attrs,
        )
        partial.rename(path)
        return cls(path)

    # Times and pieces ---------------------------------------------------------------
    @property
    def times(self):
        return self.start + self.step * np.arange(self.n)

    @property
    def n_pieces(self):
        return -(-self.n // self.per_piece)

    def piece(self, number) -> range:
        """Time steps in this piece."""
        start = number * self.per_piece
        return range(start, min(start + self.per_piece, self.n))

    def file(self, number) -> Path:
        return self.path / "data" / "c" / str(number) / "0" / "0" / "0"

    def missing(self) -> list[int]:
        return [i for i in range(self.n_pieces) if not self.file(i).exists()]

    # Reading and writing --------------------------------------------------------------
    def write(self, number, data):
        """Write one piece: (time, field, lat, lon)."""
        if not np.isfinite(data).all():
            raise ValueError(f"piece {number} has missing or infinite values")
        steps = self.piece(number)
        assert len(data) == len(steps)
        if self.keepbits:
            data = round_bits(data, self.keepbits)
        self.data[steps.start : steps.stop] = data

    def read(self, index) -> np.ndarray:
        """All fields at one time."""
        if not 0 <= index < self.n:
            raise MissingData(
                f"no data at {clock.text(self.start + index * self.step, self.calendar)}"
                f", {self.path} has {clock.text(int(self.times[0]), self.calendar)} to "
                f"{clock.text(int(self.times[-1]), self.calendar)}"
            )
        try:
            data = self.data[index]
        except Exception as error:
            raise MissingData(
                f"{self.file(index // self.per_piece)} is damaged ({error}). Delete it "
                "and preprocess again: only the missing pieces are made."
            ) from error
        if np.isnan(data).any():
            raise MissingData(
                f"{self.file(index // self.per_piece)} is missing or incomplete. "
                "Preprocess again: only the missing pieces are made."
            )
        return data

    def to_xarray(self) -> xr.Dataset:
        """Everything as a normal dataset with one variable per field (nothing is read)."""
        ds = xr.open_zarr(self.path, chunks=None, consolidated=False)
        return ds["data"].to_dataset("field")


class Region:
    """A part of a store, for tracking in a region. Looks like a store itself.

    Every read still decompresses the whole globe (about 20 ms at 0.25 degrees), which is
    the price of having one file per time step.
    """

    def __init__(self, store, west, south, east, north):
        self.store = store
        lat, lon = store.lat, store.lon
        self.rows = np.flatnonzero((lat >= south) & (lat <= north))
        if west < east:
            self.columns = np.flatnonzero((lon >= west) & (lon <= east))
        else:  # across the dateline: first the part in the west, then the east
            self.columns = np.concatenate(
                [np.flatnonzero(lon > west), np.flatnonzero(lon < east)]
            )
        self.lat, self.lon = lat[self.rows], lon[self.columns]
        self.ny, self.nx = len(self.lat), len(self.lon)
        for name in ("n", "start", "step", "times", "calendar"):
            setattr(self, name, getattr(store, name))
        self.identity = [store.identity, west, south, east, north]

    def read(self, index):
        return self.store.read(index)[:, self.rows[:, None], self.columns]


def round_bits(data, keepbits):
    """Set the last bits to zero, which compresses better. The relative error is at most
    2 ** -(keepbits + 1)."""
    from numcodecs import BitRound

    data = np.ascontiguousarray(data, "f4")
    # `encode` returns the bits as integers: look at them as floats, don't convert them
    return BitRound(keepbits).encode(data).view("f4").reshape(data.shape)


def from_main(folder, path, **options) -> Store:
    """Convert the preprocessed files of main, to compare only the tracking."""
    files = sorted(Path(folder).glob("*_fluxes_storages.nc"))
    decoder = xr.coders.CFDatetimeCoder(use_cftime=True)
    datasets = [xr.open_dataset(f, decode_times=decoder) for f in files]
    dates = [t for ds in datasets for t in ds.time.values]
    first = datasets[0]
    lat, lon = first.latitude.values, first.longitude.values
    times = [clock.from_cftime(t) for t in dates]
    store = Store.create(path, lat, lon, times, dates[0].calendar, **options)
    position = {t: i for i, t in enumerate(times)}
    lookup = {
        position[clock.from_cftime(t)]: (ds, i)
        for ds in datasets
        for i, t in enumerate(ds.time.values)
    }
    for number in store.missing():
        data = [
            np.stack([lookup[step][0][f][lookup[step][1]].values for f in FIELDS])
            for step in store.piece(number)
        ]
        store.write(number, np.stack(data))
    return store
