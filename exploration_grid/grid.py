"""Prototype: a grid as cells and faces. Everything the tracking needs to know about a grid.

Cells are numbered 0, 1, 2, ... Each face lies between two cells: `first` and `second`.
A positive flow goes from the first to the second.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_array

RADIUS = 6.371e6


@dataclass
class Grid:
    area: np.ndarray  # of each cell [m2]
    centre: np.ndarray  # of each cell: x, y, z on a sphere with radius 1
    first: np.ndarray  # for each face, the cell on one side
    second: np.ndarray  # and on the other
    normal: np.ndarray  # for each face: length [m] times the direction (x, y, z)
    edge: np.ndarray  # True for cells with a side that has no neighbour

    def __post_init__(self):
        n, m = len(self.area), len(self.first)
        faces = np.arange(m)
        ones = np.ones(m)
        # What each cell receives through its faces: + in the second cell, - in the first
        self.receive = csr_array(
            (np.r_[ones, -ones], (np.r_[self.second, self.first], np.r_[faces, faces])),
            (n, m),
        )
        x, y, z = self.centre.T
        r = np.hypot(x, y)
        east = np.stack([-y / r, x / r, 0 * x], 1)
        north = np.cross(self.centre, east)
        # The mean of the vectors in both cells, in the direction of the face
        self.weights = [
            (np.einsum("ij,ij->i", v[c], self.normal) / 2)
            for v in (east, north)
            for c in (self.first, self.second)
        ]

    def flow(self, fx, fy):
        """Water through each face [kg s-1], from eastward and northward transport [kg m-1 s-1]."""
        a, b, c, d = self.weights
        i, j = self.first, self.second
        return a * fx[..., i] + b * fx[..., j] + c * fy[..., i] + d * fy[..., j]

    def add_up(self, moves):
        """What each cell receives, minus what it gives, from what moves through the faces."""
        return (self.receive @ np.atleast_2d(moves).T).T.reshape(
            *moves.shape[:-1], len(self.area)
        )


def to_xyz(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1
    )


def from_corners(corners, centre=None):
    """Make a grid from the corners of each cell: [cell, corner, xyz], counterclockwise.

    Works for any grid whose cells share complete sides.
    """
    n, k, _ = corners.shape
    # The same corner in two cells gets the same number
    points = np.round(corners.reshape(-1, 3) * 1e8).astype(np.int64)
    _, number = np.unique(points, axis=0, return_inverse=True)
    number = number.reshape(n, k)
    nxt = np.roll(np.arange(k), -1)
    a, b = number.ravel(), number[:, nxt].ravel()
    p, q = corners.reshape(-1, 3), corners[:, nxt].reshape(-1, 3)
    cell = np.repeat(np.arange(n), k)
    real = a != b  # a cell at the pole has a side without length
    a, b, p, q, cell = a[real], b[real], p[real], q[real], cell[real]

    # Two cells with the same side share a face
    key = np.minimum(a, b) * (number.max() + 1) + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    s = key[order]
    pair = np.flatnonzero(s[1:] == s[:-1])
    i, j = order[pair], order[pair + 1]
    edge = np.ones(len(key), bool)
    edge[i] = edge[j] = False

    # Counterclockwise: the outside is to the right of the side, so side x up points outward
    normal = np.cross(q[i] - p[i], (p[i] + q[i]) / 2)
    side = np.linalg.norm(q[i] - p[i], axis=1)
    length = 2 * np.arcsin(side / 2) * RADIUS
    normal *= (length / np.linalg.norm(normal, axis=1))[:, None]

    if centre is None:
        centre = corners.mean(1)
        centre /= np.linalg.norm(centre, axis=1)[:, None]
    area = np.zeros(n)
    for m in range(1, k - 1):  # triangles on the sphere
        u, v, w = corners[:, 0], corners[:, m], corners[:, m + 1]
        top = np.einsum("ij,ij->i", u, np.cross(v, w))
        dot = lambda s, t: np.einsum("ij,ij->i", s, t)
        area += 2 * np.arctan2(top, 1 + dot(u, v) + dot(v, w) + dot(w, u))
    is_edge = np.zeros(n, bool)
    is_edge[cell[edge]] = True
    return Grid(area * RADIUS**2, centre, cell[i], cell[j], normal, is_edge)


def quads(x, y, transform=lambda x, y: (x, y)):
    """Corners of the cells of a grid with rows and columns, from the edges x and y (increasing)."""
    X, Y = np.meshgrid(x, y)
    P = to_xyz(*transform(X, Y))
    return np.stack([P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]], 2).reshape(
        -1, 4, 3
    )


def latlon(step, west=-180, east=180, south=-90, north=90):
    x, y = (
        np.arange(west, east + step / 2, step),
        np.arange(south, north + step / 2, step),
    )
    lon, lat = np.meshgrid((x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2)
    return from_corners(quads(x, y), to_xyz(lon.ravel(), lat.ravel()))


def lambert(n=200, size=22e3, lat=50, lon=8):
    from pyproj import Transformer

    crs = f"+proj=lcc +lat_0={lat} +lon_0={lon} +lat_1={lat} +lat_2={lat} +R={RADIUS}"
    t = Transformer.from_crs(crs, f"+proj=longlat +R={RADIUS}", always_xy=True)
    x = (np.arange(n + 1) - n / 2) * size
    return from_corners(quads(x, x, t.transform))


def healpix(nside):
    import healpy

    b = healpy.boundaries(nside, np.arange(12 * nside**2), step=1, nest=True)
    c = np.moveaxis(b, 1, 2)
    m = np.stack(healpy.pix2vec(nside, np.arange(len(c)), nest=True), 1)
    if np.einsum("j,j", np.cross(c[0, 1] - c[0, 0], c[0, 2] - c[0, 1]), m[0]) < 0:
        c = c[:, ::-1]
    return from_corners(c, m)


# --- What the user of the grid writes ------------------------------------------------


def advect(fraction, flow, grid):  # one layer
    """Return how the tracked water changes by the wind: a tracked part of the water moves along.

    A positive flow goes from the first to the second cell of a face, so it takes water from
    the first. A negative flow takes it from the second.
    """
    moves = np.maximum(flow, 0) * fraction[grid.first]
    moves += np.minimum(flow, 0) * fraction[grid.second]
    return grid.receive @ moves


def advect_layers(fraction, flow, grid):
    return np.stack([advect(f, w, grid) for f, w in zip(fraction, flow)])


def advect_mc(fraction, flow, grid):
    """The same with less diffusion: correct upwind with the gradient, where that is safe."""
    # Gradient in each cell (x, y, z), from its mean at the faces (Green-Gauss)
    a, b = fraction[..., grid.first], fraction[..., grid.second]
    parts = [grid.add_up(-(a + b) / 2 * n) for n in grid.normal.T]
    one = grid.add_up(
        np.ones(len(grid.first)) * -1 * grid.normal.T
    )  # sides without a face
    gradient = np.stack(
        [(p - fraction * o) / grid.area for p, o in zip(parts, one)], -1
    )
    up = np.where(flow > 0, grid.first, grid.second)
    down = np.where(flow > 0, grid.second, grid.first)
    layers = np.arange(len(fraction))[:, None]
    here, there = fraction[layers, up], fraction[layers, down]
    distance = (grid.centre[down] - grid.centre[up]) * RADIUS
    jump = there - here
    before = 2 * np.einsum("lfi,lfi->lf", gradient[layers, up], distance) - jump
    ratio = before / np.where(jump == 0, 1, jump)
    limiter = np.maximum(0, np.minimum(np.minimum(2 * ratio, (1 + ratio) / 2), 2))
    return grid.add_up(flow * (here + limiter * jump / 2))


def upwind_matrix(flow, grid):
    """The same as `advect` for one layer, as a matrix: change = matrix @ fraction."""
    m = np.arange(len(flow))
    n = len(grid.area)
    rows = np.where(flow > 0, grid.first, grid.second)
    return grid.receive @ csr_array((flow, (m, rows)), (len(m), n))
