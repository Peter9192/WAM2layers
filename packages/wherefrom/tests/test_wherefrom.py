import numpy as np
import pytest

import wherefrom
from wherefrom import Flows, closed_stock, courant_number, infer_exchange, step, trace


def random_system(layers=2, ny=6, nx=7, steps=25, periodic=False, open_edges=False, seed=1):
    """Stocks and flows whose budget is closed, with an amount in every cell of about 50."""
    rng = np.random.default_rng(seed)
    stocks, flows = [rng.uniform(40, 60, (layers, ny, nx))], []
    for _ in range(steps):
        x = rng.uniform(-1, 1, (layers, ny, nx + 1))
        y = rng.uniform(-1, 1, (layers, ny + 1, nx))
        if not open_edges:
            y[:, 0] = y[:, -1] = 0
            x[..., 0] = x[..., -1] = 0
        if periodic:
            x[..., 0] = x[..., -1] = rng.uniform(-1, 1, (layers, ny))
        flow = Flows(
            x,
            y,
            z=rng.uniform(-1, 1, (layers - 1, ny, nx)),
            entering=rng.uniform(0, 1, (layers, ny, nx)),
            leaving=rng.uniform(0, 1, (layers, ny, nx)),
            periodic=periodic,
        )
        flows.append(flow)
        stocks.append(closed_stock(stocks[-1], flow, dt=1.0))
    return stocks, flows


@pytest.mark.parametrize("layers", [1, 2, 4])
@pytest.mark.parametrize("periodic", [False, True])
def test_forward_and_backward_agree(layers, periodic):
    """What went from A to B is the same amount, whether you follow it forward or backward.

    This only holds as long as no cell loses more than it contains, so check that first.
    """
    stocks, flows = random_system(layers, periodic=periodic)
    assert max(courant_number(s, f, 1.0, 0.7).max() for s, f in zip(stocks, flows)) < 1
    a, b = np.zeros((2, *stocks[0].shape[1:]))
    a[1:3, 0:2] = 1
    b[2:5, 1:4] = 0.5

    forward = trace(stocks, flows, 1.0, tag=a, stir=0.7)
    backward = trace(stocks, flows, 1.0, tag=b, stir=0.7, backward=True)
    from_a_to_b = sum((s.left * b).sum() for s in forward)
    into_b_from_a = sum((s.left * a).sum() for s in backward)

    assert from_a_to_b > 1e-3  # so that we compare more than zeros
    assert into_b_from_a == pytest.approx(from_a_to_b, rel=1e-11)


def test_everything_tagged_is_everything():
    """If all that is in the system is tagged, and all that enters, it stays that way."""
    stocks, flows = random_system(3, periodic=True)
    tagged = stocks[0]
    for i, flow in enumerate(flows):
        result = step(tagged, stocks[i], flow, 1.0, tag=1.0, stir=0.5)
        tagged = result.tagged
        np.testing.assert_allclose(tagged, stocks[i + 1])
        np.testing.assert_allclose(result.left, flow.leaving)


@pytest.mark.parametrize("open_edges", [False, True])
def test_nothing_disappears_unseen(open_edges):
    """Also when the stocks are nonsense, and the limits have to do a lot of work."""
    _, flows = random_system(3, open_edges=open_edges)
    rng = np.random.default_rng(3)
    absorbing = rng.random((6, 7)) > 0.8
    tagged = np.zeros((3, 6, 7))
    seen = dict(escaped=0, lost=0, gained=0)
    for flow in flows:
        stock, next_stock = rng.uniform(0, 3, (2, 3, 6, 7))
        s = step(tagged, stock, flow, 1.0, 1.0, next_stock, stir=1, absorbing=absorbing)
        assert s.tagged.min() >= 0
        assert np.all(s.tagged <= next_stock * (1 + 1e-12))
        out = s.left.sum() + s.escaped.sum() + s.lost.sum() - s.gained.sum()
        assert s.tagged.sum() == pytest.approx(tagged.sum() + s.entered.sum() - out)
        tagged = s.tagged
        for name in seen:
            seen[name] += getattr(s, name).sum()
    assert min(seen.values()) > 1  # otherwise this test doesn't test the limits


def test_excess_moves_to_the_other_layer_before_it_is_lost():
    still = Flows(np.zeros((2, 1, 2)), np.zeros((2, 2, 1)))
    tagged = np.array([5.0, 1.0]).reshape(2, 1, 1)
    room = np.array([3.0, 4.0]).reshape(2, 1, 1)
    s = step(tagged, 10 * room, still, 1.0, next_stock=room)
    np.testing.assert_allclose(s.tagged.ravel(), [3, 3])
    assert s.lost.sum() == 0
    s = step(tagged, 10 * room, still, 1.0, next_stock=room / 2)
    np.testing.assert_allclose(s.tagged.ravel(), [1.5, 2])
    np.testing.assert_allclose(s.lost, 2.5)


def test_moves_with_the_flow():
    flows = Flows(np.full((1, 1, 5), 2.0), np.zeros((1, 2, 4)), periodic=True)
    stock = np.full((1, 1, 4), 10.0)
    tagged = np.array([[[0.0, 0, 0, 10]]])
    s = step(tagged, stock, flows, dt=1)
    np.testing.assert_allclose(s.tagged, [[[2, 0, 0, 8]]])
    s = step(tagged, stock, flows.reversed(), dt=1)
    np.testing.assert_allclose(s.tagged, [[[0, 0, 2, 8]]])
    s = step(tagged, stock, Flows(flows.x, flows.y), dt=1)  # not periodic: over the edge
    np.testing.assert_allclose(s.tagged, [[[0, 0, 0, 8]]])
    np.testing.assert_allclose(s.escaped, [[0, 0, 0, 2]])


def test_stirring_mixes_the_layers():
    down = Flows(np.zeros((2, 1, 2)), np.zeros((2, 2, 1)), z=np.full((1, 1, 1), 1.0))
    stock = np.array([10.0, 20]).reshape(2, 1, 1)
    tagged = np.array([5.0, 0]).reshape(2, 1, 1)
    # Half of what flows down is tagged. With stir=2, another 2 go down and 2 come up.
    for stir, expected in [(0, 0.5), (2, 1.5)]:
        s = step(tagged, stock, down, 1.0, stir=stir)
        np.testing.assert_allclose(s.tagged.ravel(), [5 - expected, expected])


def test_no_more_than_everything_is_tagged():
    leaking = Flows(np.zeros((1, 1, 2)), np.zeros((1, 2, 1)), leaving=np.full((1, 1, 1), 3.0))
    s = step(np.full((1, 1, 1), 20.0), np.full((1, 1, 1), 10.0), leaking, 1.0)
    assert s.left.item() == 3


@pytest.mark.parametrize("layers", [2, 5])
def test_infer_exchange_finds_the_exchange(layers):
    stocks, flows = random_system(layers, periodic=True)
    found = infer_exchange(stocks[0], stocks[1], flows[0], 1.0)
    np.testing.assert_allclose(found, flows[0].z, atol=1e-10)


def test_infer_exchange_divides_the_error_in_proportion():
    stock, next_stock = np.array([[10.0, 6], [8, 7]]).reshape(2, 2, 1, 1)
    still = Flows(np.zeros((2, 1, 2)), np.zeros((2, 2, 1)))
    # the total goes from 16 to 15; 8/15 of that error belongs to the upper layer
    expected = 2 - 8 / 15
    assert infer_exchange(stock, next_stock, still, 1.0).item() == pytest.approx(expected)
    limited = infer_exchange(stock, next_stock, still, 1.0, stir=9).item()
    assert limited == pytest.approx(6.5 / 10)


def test_courant_number():
    stocks, flows = random_system(2, open_edges=True)
    share = np.ones_like(stocks[0])
    everything = courant_number(stocks[0], flows[0], 1.0)
    # in one step, a single full cell loses exactly this part
    one = np.zeros_like(share)
    one[1, 2, 3] = stocks[0][1, 2, 3]
    s = step(one, stocks[0], flows[0], 1.0, next_stock=1e9 * share)
    assert 1 - s.tagged[1, 2, 3] / one[1, 2, 3] == pytest.approx(everything[1, 2, 3])


def test_empty_cells_and_no_flow():
    still = Flows(np.zeros((2, 3, 4)), np.zeros((2, 4, 3)), np.zeros((1, 3, 3)))
    empty = np.zeros((2, 3, 3))
    assert not infer_exchange(empty, empty, still, 1.0).any()
    assert not step(empty, empty, still, 1.0).tagged.any()


def test_wrong_shapes_are_refused():
    with pytest.raises(ValueError, match="y flows should be"):
        Flows(np.zeros((1, 3, 4)), np.zeros((1, 3, 3)))
    with pytest.raises(ValueError, match="stocks"):
        list(trace([1], [1], 1, 1))


def test_to_faces():
    x, y = wherefrom.to_faces(np.array([[1.0, 3, 5]]), np.zeros((1, 3)), periodic=True)
    np.testing.assert_allclose(x, [[3, 2, 4, 3]])
    assert y.shape == (2, 3)
