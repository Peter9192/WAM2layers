"""Follow the tagged part of a stock."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from wherefrom.budget import closed_stock
from wherefrom.flows import Flows, net_inflow, through_edges


@dataclass(frozen=True)
class Step:
    """The result of one time step. Everything is an amount of tagged material.

    Nothing disappears unseen. Summed over the grid:
    `tagged` = tagged before + entered - left - escaped - lost + gained
    """

    tagged: np.ndarray
    """(layer, y, x): tagged material at the end of the step."""
    entered: np.ndarray
    """(layer, y, x): newly tagged material."""
    left: np.ndarray
    """(layer, y, x): tagged material in what left the system."""
    escaped: np.ndarray
    """(y, x): went out through the edge of the grid or into an absorbing cell."""
    lost: np.ndarray
    """(y, x): removed, because the cell can't contain more tagged material than its stock."""
    gained: np.ndarray
    """(y, x): added, because the amount of tagged material became negative."""


def step(
    tagged: np.ndarray,
    stock: np.ndarray,
    flows: Flows,
    dt: float,
    tag: np.ndarray | float = 0.0,
    next_stock: np.ndarray | None = None,
    stir: float = 0.0,
    absorbing: np.ndarray | None = None,
) -> Step:
    """Move tagged material one time step ahead.

    Within a cell everything is perfectly mixed: whatever flows out contains the same share of
    tagged material as the cell does.

    To go back in time, use `flows.reversed()` and swap `stock` and `next_stock`. Then `tag`
    marks part of what *left* the system, and `left` tells where that had *entered*.

    Args:
        tagged: (layer, y, x), tagged material at the start of the step.
        stock: (layer, y, x), all material at the start of the step.
        flows: flows during the step.
        dt: length of the step.
        tag: which part (0 to 1) of `flows.entering` to tag; can be an array of (y, x).
        next_stock: all material at the end of the step. If it isn't given, it follows from
            the flows. If it is, it doesn't have to agree with them: too much tagged material
            in a layer first moves to other layers, and is lost if these are full as well.
        stir: mix neighbouring layers, by exchanging `stir` times the flow between them in both
            directions.
        absorbing: (y, x), True for cells where tagged material disappears (`escaped`), such as
            the edge of a region.
    """
    if next_stock is None:
        next_stock = closed_stock(stock, flows, dt)
    share = np.divide(tagged, stock, out=np.zeros(stock.shape), where=stock > 0)
    np.minimum(share, 1, out=share)

    entered = np.broadcast_to(dt * tag * flows.entering, stock.shape)
    left = dt * flows.leaving * share
    new = tagged + dt * net_inflow(share, flows, stir) + entered - left

    escaped = dt * through_edges(share, flows).sum(axis=0)
    if absorbing is not None:
        escaped = escaped + np.where(absorbing, new.sum(axis=0), 0)
        new = np.where(absorbing, 0, new)

    new, lost = _fit(new, next_stock)
    gained = np.maximum(-new, 0).sum(axis=0)
    return Step(np.maximum(new, 0), entered, left, escaped, lost, gained)


def _fit(tagged: np.ndarray, stock: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Move what doesn't fit in a layer to the layers with room, in proportion to the room."""
    excess = np.maximum(tagged - stock, 0)
    too_much = excess.sum(axis=0)
    if not too_much.any():
        return tagged, too_much
    tagged = tagged - excess
    room = stock - tagged
    total_room = room.sum(axis=0)
    moved = np.minimum(too_much, total_room)
    part = np.divide(moved, total_room, out=np.zeros(moved.shape), where=total_room > 0)
    return tagged + part * room, too_much - moved


def trace(
    stocks: Sequence[np.ndarray],
    flows: Sequence[Flows],
    dt: float,
    tag: np.ndarray | float,
    backward: bool = False,
    **options,
) -> Iterator[Step]:
    """Trace through a whole period that fits in memory; gives the result of every step.

    Args:
        stocks: the stock at the start of every step, and at the end of the last one.
        flows: the flows during every step: one less than the number of stocks.
        dt: length of a step.
        tag: forward, the part of what enters to follow; backward, the part of what leaves.
        backward: start at the end, to find where the tagged material came from.
        options: `stir` and `absorbing`, see `step`.
    """
    if len(stocks) != len(flows) + 1:
        raise ValueError(f"{len(flows)} steps need {len(flows) + 1} stocks, not {len(stocks)}.")
    if backward:
        stocks = stocks[::-1]
        flows = [flow.reversed() for flow in flows[::-1]]
    tagged = np.zeros(np.shape(stocks[0]))
    for i, flow in enumerate(flows):
        result = step(tagged, stocks[i], flow, dt, tag, stocks[i + 1], **options)
        tagged = result.tagged
        yield result
