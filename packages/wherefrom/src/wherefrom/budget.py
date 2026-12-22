"""Things that follow from the budget: what enters a cell and doesn't leave stays in it."""

import numpy as np

from wherefrom.flows import Flows


def net_change(flows: Flows) -> np.ndarray:
    """What the flows add to the stock of every cell, per time."""
    net = flows.x[..., :-1] - flows.x[..., 1:]
    net = net + flows.y[..., :-1, :] - flows.y[..., 1:, :]
    if flows.z is not None:
        net[:-1] -= flows.z
        net[1:] += flows.z
    return net + flows.entering - flows.leaving


def closed_stock(stock: np.ndarray, flows: Flows, dt: float) -> np.ndarray:
    """The stock after `dt`, if the flows are all that changes it."""
    return stock + dt * net_change(flows)


def infer_exchange(
    stock: np.ndarray, next_stock: np.ndarray, flows: Flows, dt: float, stir: float = 0.0
) -> np.ndarray:
    """Find the exchange between the layers from the change in the stocks.

    Measured or modelled flows never explain the change in the stock exactly. The exchange
    between layers can close the budget of each layer, but not that of the whole column. The
    error that remains is divided over the layers in proportion to their stock.

    With a coarse grid or time step the exchange can be more than a layer contains. It is
    limited, such that together with the mixing (see `stir` in `step`) at most the average
    stock of the smallest of the two layers is exchanged. A layer between two others can
    lose material on both sides, so then the limit is half of that.

    Args:
        stock, next_stock: (layer, y, x), at the start and the end of the time step.
        flows: flows during the time step. The exchange `z` is ignored.
        dt: length of the time step.
        stir: extra mixing between the layers, as in `step`.

    Returns:
        (layer - 1, y, x): exchange, for `Flows.z`.
    """
    sideways = Flows(flows.x, flows.y, None, flows.entering, flows.leaving, flows.periodic)
    unexplained = next_stock - stock - dt * net_change(sideways)
    error = next_stock * _divide(unexplained.sum(axis=0), next_stock.sum(axis=0))
    exchange = -np.cumsum(unexplained - error, axis=0)[:-1]

    average = 0.5 * (stock + next_stock)
    limit = np.minimum(average[:-1], average[1:]) / (1 + stir)
    if len(stock) > 2:
        limit = limit / 2
    return np.clip(exchange, -limit, limit) / dt


def courant_number(stock: np.ndarray, flows: Flows, dt: float, stir: float = 0.0) -> np.ndarray:
    """The part of the stock of each cell that leaves it in one time step.

    Above 1, more leaves than there is, and tracing is no longer reliable: use a smaller step.
    """
    out = np.maximum(flows.x[..., 1:], 0) - np.minimum(flows.x[..., :-1], 0)
    out = out + np.maximum(flows.y[..., 1:, :], 0) - np.minimum(flows.y[..., :-1, :], 0)
    out = out + flows.leaving
    if flows.z is not None:
        mixed = stir * np.abs(flows.z)
        out[:-1] += np.maximum(flows.z, 0) + mixed
        out[1:] += np.maximum(-flows.z, 0) + mixed
    return dt * _divide(out, stock)


def _divide(a, b):
    """a / b, and 0 where b is 0."""
    return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b != 0)
