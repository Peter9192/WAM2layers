"""Cut columns at any position. All arrays have the levels in the first dimension."""

from dataclasses import dataclass

import numpy as np


class Points:
    """Columns with values at points, that change linearly from one point to the next.

    Args:
        position: where the points are, for instance the pressure or the depth: (level,) if that
            is the same everywhere, or (level, ...). Increasing or decreasing with level.
        start, end: where the column starts (lowest position) and ends (highest position), if
            that isn't at the first and the last point: one number, or one per column. Points
            outside the column, such as pressure levels below a mountain surface, are ignored.
    """

    def __init__(self, position, start=None, end=None):
        position, self._flip = _increasing(position)
        start = position[0] if start is None else np.asarray(start)
        end = position[-1] if end is None else np.asarray(end)
        shape = np.broadcast_shapes(position.shape[1:], start.shape, end.shape)
        position = _add_dimensions(position, len(shape))
        self._before, self._after = position <= start, position >= end
        start, end = np.broadcast_to(start, shape), np.broadcast_to(end, shape)
        if np.any(start >= end):
            raise ValueError("The start of every column should be before its end.")
        inside = np.broadcast_to(np.clip(position, start, end), (len(position), *shape))
        self._edges = np.concatenate([start[None], inside, end[None]])

    def between(self, a, b) -> "Part":
        """The part of the columns between positions a and b (numbers, or one per column)."""
        lower, upper = self._edges[:-1], self._edges[1:]
        low, high = np.maximum(lower, a), np.minimum(upper, b)
        thickness = np.maximum(high - low, 0)
        distance = 0.5 * (low + high) - lower
        weight = np.divide(distance, upper - lower, out=np.zeros(low.shape), where=thickness > 0)
        return Part(thickness, lambda values, start, end: self._at(weight, values, start, end))

    def _at(self, weight, values, start, end):
        """Interpolate between the points."""
        values = np.asarray(values)
        values = values[::-1] if self._flip else values
        values = _add_dimensions(values, weight.ndim - 1)
        shape = (len(values), *np.broadcast_shapes(values.shape[1:], weight.shape[1:]))
        values = np.broadcast_to(values, shape)
        # Without a value for the end of the column, use the nearest point inside it
        outside = np.broadcast_to(self._before | self._after, shape)
        if start is None:
            start = _pick(values, np.argmin(outside, axis=0))
        if end is None:
            end = _pick(values, len(values) - 1 - np.argmin(outside[::-1], axis=0))
        values = np.where(self._before, start, np.where(self._after, end, values))
        start, end = (np.broadcast_to(x, shape[1:])[None] for x in (start, end))
        values = np.concatenate([start, values, end])
        return values[:-1] + weight * (values[1:] - values[:-1])


class Layers:
    """Columns with averages over layers, like the output of most models.

    Args:
        edges: the positions of the edges between the layers, so one more than there are layers:
            (level + 1,) or (level + 1, ...). Increasing or decreasing with level.
    """

    def __init__(self, edges):
        self._edges, self._flip = _increasing(edges)

    def between(self, a, b) -> "Part":
        """The part of the columns between positions a and b (numbers, or one per column)."""
        ndim = max(self._edges.ndim - 1, np.ndim(a), np.ndim(b))
        edges = _add_dimensions(self._edges, ndim)
        thickness = np.maximum(np.minimum(edges[1:], b) - np.maximum(edges[:-1], a), 0)

        def sample(values, start, end):
            if start is not None or end is not None:
                raise TypeError("Averages over layers don't need values at the ends of a column.")
            values = np.asarray(values)
            values = _add_dimensions(values[::-1] if self._flip else values, ndim)
            return np.broadcast_to(values, np.broadcast_shapes(values.shape, thickness.shape))

        return Part(thickness, sample)


@dataclass(frozen=True)
class Part:
    """A part of the columns. Make it with the method `between` of `Points` or `Layers`."""

    thickness: np.ndarray
    """(piece, ...): size of the pieces of this part. Zero for pieces that are outside it."""
    _sample: callable

    def sample(self, values, start=None, end=None) -> np.ndarray:
        """The value halfway every piece: (piece, ...).

        Useful to multiply fields: `(part.sample(q) * part.sample(u) * part.thickness).sum(0)`.
        For points, `start` and `end` are the values at the ends of the column. By default the
        value of the nearest point is used.
        """
        return self._sample(values, start, end)

    def integral(self, values, start=None, end=None) -> np.ndarray:
        """Integral of the values over position."""
        return (self.sample(values, start, end) * self.thickness).sum(axis=0)

    def mean(self, values, start=None, end=None) -> np.ndarray:
        """Average of the values. NaN where this part of the column is empty."""
        total = self.thickness.sum(axis=0)
        return self.integral(values, start, end) / np.where(total > 0, total, np.nan)


def _increasing(position):
    position = np.asarray(position)
    steps = np.diff(position, axis=0)
    if np.all(steps >= 0):
        return position, False
    if np.all(steps <= 0):
        return position[::-1], True
    raise ValueError("Positions should only increase, or only decrease, with level.")


def _add_dimensions(array, ndim):
    """Turn (level,) into (level, 1, 1), so that it is the same in every column."""
    if array.ndim == 1 and ndim:
        return array.reshape(-1, *[1] * ndim)
    return array


def _pick(values, level):
    return np.take_along_axis(values, level[None], axis=0)[0]
