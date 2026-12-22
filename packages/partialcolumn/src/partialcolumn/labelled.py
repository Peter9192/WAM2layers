"""The same for xarray, where dimensions have names."""

from typing import TYPE_CHECKING

import numpy as np

from partialcolumn.column import Layers, Points

if TYPE_CHECKING:
    import xarray as xr


def integral(
    values: "xr.DataArray",
    position: "xr.DataArray",
    a,
    b,
    dim: str,
    column: tuple = (None, None),
    ends: tuple = (None, None),
) -> "xr.DataArray":
    """Integrate a DataArray over position, from a to b.

    Args:
        values: at points, or averages over layers.
        position: position of the points, or of the edges of the layers. In that case it is one
            longer in `dim` than the values.
        a, b: boundaries: numbers, or DataArrays without `dim`.
        dim: name of the vertical dimension.
        column: for points, where the columns start and end (see `Points`).
        ends: for points, the values at the start and the end of the columns.
    """
    return _apply("integral", values, position, a, b, dim, column, ends)


def mean(values, position, a, b, dim, column=(None, None), ends=(None, None)):
    """Average of a DataArray between a and b. The arguments are those of `integral`."""
    return _apply("mean", values, position, a, b, dim, column, ends)


def _apply(what, values, position, a, b, dim, column, ends):
    import xarray as xr

    flat = values.isel({dim: 0}, drop=True)
    for other in (position.isel({dim: 0}, drop=True), a, b, *column, *ends):
        if isinstance(other, xr.DataArray):
            flat, _ = xr.broadcast(flat, other)

    def numbers(array):
        """To numpy, with the levels first and the other dimensions as in the result."""
        if not isinstance(array, xr.DataArray):
            return array
        if array.dims == (dim,):
            return array.values
        order = [dim] if dim in array.dims else []
        missing = [d for d in flat.dims if d not in array.dims]
        return array.expand_dims(missing).transpose(*order, *flat.dims).values

    if position.sizes[dim] == values.sizes[dim] + 1:
        columns = Layers(numbers(position))
    elif position.sizes[dim] == values.sizes[dim]:
        columns = Points(numbers(position), *map(numbers, column))
    else:
        raise ValueError(f"Expected as many positions as values in {dim!r}, or one more.")
    part = columns.between(numbers(a), numbers(b))
    result = getattr(part, what)(numbers(values), *map(numbers, ends))
    return flat.copy(data=np.broadcast_to(result, flat.shape))
