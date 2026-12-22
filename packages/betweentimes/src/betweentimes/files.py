"""Interpolate between the times in a series of files."""

from collections.abc import Callable, Iterable
from pathlib import Path

from betweentimes.between import Between


def from_files(
    paths: Iterable[str | Path] | str | Path,
    variables: list[str] | None = None,
    prepare: Callable | None = None,
    time: str = "time",
    ahead: int = 0,
    method: str = "linear",
    **options,
) -> Between:
    """Interpolate between the times in one or more files that xarray can open.

    Every file can contain one or more times. The files are opened one by one to find these, but
    fields are only read when they are needed. The result is an xarray dataset for the moment
    that you ask for.

    Args:
        paths: the files, in any order. Together they should have every time once.
        variables: which variables to read; the default is all of them.
        prepare: function that changes the dataset before it is read, for example to select a
            region: `lambda ds: ds.sel(lat=slice(60, 40))`.
        time: name of the time coordinate.
        ahead, method: see `Between`.
        options: passed on to `xarray.open_dataset`.
    """
    import xarray as xr

    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    file_of = {}
    for path in paths:
        with xr.open_dataset(path, **options) as ds:
            for t in ds.indexes[time]:
                if t in file_of:
                    raise ValueError(f"{time} = {t} is in {file_of[t]} and in {path}.")
                file_of[t] = path

    class Files(Between):
        opened = None, None  # path, dataset

        def close(self):
            super().close()
            if self.opened[1] is not None:
                self.opened[1].close()

    def load(t):
        path, ds = files.opened
        if path != file_of[t]:
            if ds is not None:
                ds.close()
            ds = xr.open_dataset(file_of[t], cache=False, **options)
            files.opened = file_of[t], ds
        field = ds if variables is None else ds[variables]
        if prepare:
            field = prepare(field)
        return field.sel({time: t}).load()

    files = Files(sorted(file_of), load, ahead, method)
    return files
