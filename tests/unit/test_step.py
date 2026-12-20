import numpy as np

from wam2layers.tracking.core import Grid, face_fluxes, move


def test_mass_balance():
    """No moisture gets lost, even if the fluxes are too large for the timestep.

    With such large fluxes, some grid cells become negative, and others become too full.
    The model corrects that, and reports it as gains and losses.
    """
    random = np.random.default_rng(seed=1)
    n_lat, n_lon = 20, 30
    s_start, s_end = random.uniform(5, 15, size=(2, 2, n_lat, n_lon))
    s_track = s_start * random.uniform(0, 1, size=s_start.shape)
    source, sink = random.uniform(0, 1, size=(2, 2, n_lat, n_lon))

    grid = Grid.create(area=1, dx=1, dy=1, shape=(n_lat, n_lon))
    fx, fy = face_fluxes(*random.uniform(-10, 10, size=(2, 2, n_lat, n_lon)), grid)
    new_s_track, tracked, losses, gains = move(
        s_track,
        s_start,
        s_end,
        fx=fx,
        fy=fy,
        fz=random.uniform(-10, 10, size=(n_lat, n_lon)),
        source=source,
        sink=sink,
        grid=grid,
        dt=1,
        kvf=3,
    )

    assert losses[1:-1, 1:-1].sum() > 0
    assert gains.sum() > 0
    before = s_track.sum() + source.sum() + gains.sum()
    after = new_s_track.sum() + tracked.sum() + losses.sum()
    np.testing.assert_allclose(after, before)


def test_excess_moves_to_the_other_layer():
    """If a layer has more tracked than total moisture, the excess goes to the other.

    Only what doesn't fit in either layer is lost.
    """
    shape = (2, 5, 5)
    s_total = np.full(shape, 10.0)
    s_track = np.zeros(shape)
    s_track[0, 2, 2], s_track[1, 2, 3] = 12, 15  # 2 too much below, 5 too much above
    s_track[0, 2, 3] = 8  # 2 of the excess fits below

    new_s_track, _, losses, gains = move(
        s_track,
        s_total,
        s_total,
        fx=np.zeros(shape),
        fy=np.zeros(shape),
        fz=np.zeros(shape[1:]),
        source=0,
        sink=0,
        grid=Grid.create(area=1, dx=1, dy=1, shape=shape[1:]),
        dt=1,
        kvf=3,
    )

    np.testing.assert_allclose(new_s_track[:, 2, 2], [10, 2])
    np.testing.assert_allclose(new_s_track[:, 2, 3], [10, 10])
    np.testing.assert_allclose(losses[2, 2:4], [0, 3])
    np.testing.assert_allclose(gains, 0)
