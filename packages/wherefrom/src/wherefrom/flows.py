"""The flows between the cells of a layered grid."""

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Flows:
    """Flows through the faces of a grid with dimensions (layer, y, x).

    All flows are amounts per time, for instance kg/s, and not per area. A flow is positive
    when it goes towards a higher index.
    """

    x: np.ndarray
    """(layer, y, x + 1): `x[..., i]` flows from cell i-1 into cell i."""
    y: np.ndarray
    """(layer, y + 1, x): `y[:, j, :]` flows from cell j-1 into cell j."""
    z: np.ndarray | None = None
    """(layer - 1, y, x): `z[k]` flows from layer k into layer k+1."""
    entering: np.ndarray | float = 0.0
    """(layer, y, x): what enters from outside the system, never negative."""
    leaving: np.ndarray | float = 0.0
    """(layer, y, x): what leaves the system, never negative."""
    periodic: bool = False
    """The last cell in the x direction is next to the first. The first and the last face
    are then the same face, and must have the same flow."""

    def __post_init__(self):
        layers, ny, nx = self.shape
        if self.y.shape != (layers, ny + 1, nx):
            raise ValueError(
                f"x flows of shape {self.x.shape} belong to a grid of {self.shape}, so y "
                f"flows should be {(layers, ny + 1, nx)}, not {self.y.shape}."
            )
        if self.z is not None and self.z.shape != (layers - 1, ny, nx):
            raise ValueError(f"z flows should be {(layers - 1, ny, nx)}, not {self.z.shape}.")

    @property
    def shape(self) -> tuple[int, int, int]:
        """Shape of the grid: (layer, y, x)."""
        layers, ny, faces = self.x.shape
        return layers, ny, faces - 1

    def reversed(self) -> "Flows":
        """The same flows with time running backward: what left the system now enters it."""
        return replace(
            self,
            x=-self.x,
            y=-self.y,
            z=None if self.z is None else -self.z,
            entering=self.leaving,
            leaving=self.entering,
        )


def to_faces(
    flow_x: np.ndarray, flow_y: np.ndarray, periodic: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Average flows given at cell centres to the faces between the cells.

    Nothing flows through the outer faces of the grid, except in x if it is periodic.
    """
    *start, ny, nx = flow_x.shape
    x = np.zeros((*start, ny, nx + 1), flow_x.dtype)
    y = np.zeros((*start, ny + 1, nx), flow_y.dtype)
    x[..., 1:-1] = 0.5 * (flow_x[..., :-1] + flow_x[..., 1:])
    y[..., 1:-1, :] = 0.5 * (flow_y[..., :-1, :] + flow_y[..., 1:, :])
    if periodic:
        x[..., 0] = x[..., -1] = 0.5 * (flow_x[..., 0] + flow_x[..., -1])
    return x, y


def net_inflow(share: np.ndarray, flows: Flows, stir: float = 0.0) -> np.ndarray:
    """Net flow into every cell, if only `share` of what a cell gives counts.

    What comes in through the outer faces doesn't count. Every flow takes along the share of
    the cell that it comes from (the "upwind" or "donor cell" scheme).
    """
    west, east = np.zeros((2, *flows.x.shape), share.dtype)
    west[..., 1:], east[..., :-1] = share, share
    if flows.periodic:
        west[..., 0], east[..., -1] = share[..., -1], share[..., 0]
    through_x = np.where(flows.x > 0, west, east) * flows.x

    above, below = np.zeros((2, *flows.y.shape), share.dtype)
    above[..., 1:, :], below[..., :-1, :] = share, share
    through_y = np.where(flows.y > 0, above, below) * flows.y

    net = through_x[..., :-1] - through_x[..., 1:]
    net += through_y[..., :-1, :] - through_y[..., 1:, :]

    if flows.z is not None:
        through_z = np.where(flows.z > 0, share[:-1], share[1:]) * flows.z
        if stir:
            through_z += stir * np.abs(flows.z) * (share[:-1] - share[1:])
        net[:-1] -= through_z
        net[1:] += through_z
    return net


def through_edges(share: np.ndarray, flows: Flows) -> np.ndarray:
    """Flow out of the grid through the outer faces, counting only `share` of it."""
    out = np.zeros_like(share)
    out[..., 0, :] += np.maximum(-flows.y[..., 0, :], 0) * share[..., 0, :]
    out[..., -1, :] += np.maximum(flows.y[..., -1, :], 0) * share[..., -1, :]
    if not flows.periodic:
        out[..., 0] += np.maximum(-flows.x[..., 0], 0) * share[..., 0]
        out[..., -1] += np.maximum(flows.x[..., -1], 0) * share[..., -1]
    return out
