import numpy as np
import pytest

from wam2layers.model.grid import Grid, face_fluxes
from wam2layers.model.state import State, StepForcing
from wam2layers.model.step import courant_number, fit_in_column, step


@pytest.mark.parametrize("n_layers", [2, 5])
@pytest.mark.parametrize("dt", [1, -1])
def test_mass_balance(n_layers, dt):
    """No moisture gets lost, even if the fluxes are too large for the timestep.

    With such large fluxes, the model caps them, and corrects cells that would become
    negative or too full; it reports that as gains and losses.
    """
    random = np.random.default_rng(seed=1)
    n_lat, n_lon = 20, 30
    shape = (n_layers, n_lat, n_lon)
    s0, s1 = random.uniform(5, 15, size=(2, *shape))
    s_track = s0 * random.uniform(0, 1, size=s0.shape)
    precip, evap = random.uniform(0, 1e-3, size=(2, n_lat, n_lon))

    grid = Grid.create(area=1, dx=1, dy=1, shape=(n_lat, n_lon))
    fx, fy = face_fluxes(*random.uniform(-10, 10, size=(2, *shape)), grid)
    forcing = StepForcing(s0, s1, fx, fy, precip, evap)
    start = State.start(s_track)
    end = step(start, forcing, np.ones((n_lat, n_lon)), grid, dt, kvf=3)

    assert not np.allclose(end.s_track, s_track)  # it did move
    assert end.losses[1:-1, 1:-1].sum() > 0  # some didn't fit
    before = s_track.sum() + end.tagged.sum() + end.gains.sum()
    after = end.s_track.sum() + end.tracked.sum() + end.losses.sum()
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

    new_s_track, lost = fit_in_column(s_track, s_total)

    np.testing.assert_allclose(new_s_track[:, 2, 2], [10, 2])
    np.testing.assert_allclose(new_s_track[:, 2, 3], [10, 10])
    np.testing.assert_allclose(lost[2, 2:4], [0, 3])


def test_excess_moves_to_layers_with_room():
    """With more layers, the excess goes to all layers in the column that have room.

    The bottom layer has 6 too much. The middle one has room for 2 and the top one for
    4, so they get 2 and 4.
    """
    shape = (3, 5, 5)
    s_total = np.full(shape, 10.0)
    s_track = np.zeros(shape)
    s_track[:, 2, 2] = [16, 8, 6]

    new_s_track, lost = fit_in_column(s_track, s_total)

    np.testing.assert_allclose(new_s_track[:, 2, 2], [10, 10, 10])
    np.testing.assert_allclose(lost, 0)


def test_empty_layer():
    """A layer without moisture in some cells gives finite results and no gains.

    One layer per model level can be empty where the humidity was negative (see
    era5.move_negative_moisture). Its tracked part is 0, its Courant number 0, and the fluxes
    out of it are stopped.
    """
    random = np.random.default_rng(seed=2)
    shape = (3, 6, 7)
    s0, s1 = random.uniform(5, 15, size=(2, *shape))
    s0[1, 2:4, 2:4] = s1[1, 2:4, 2:4] = 0
    grid = Grid.create(area=1e8, dx=1e4, dy=1e4, shape=shape[1:])
    fx, fy = face_fluxes(*random.uniform(-1, 1, size=(2, *shape)), grid)
    forcing = StepForcing(s0, s1, fx, fy, np.zeros(shape[1:]), np.zeros(shape[1:]))
    tagging = np.ones(shape[1:])

    for dt in (600, -600):
        assert np.isfinite(courant_number(forcing, grid, dt)).all()
        state = step(State.start(0.5 * s0), forcing, tagging, grid, dt, kvf=3)
        for field in state:
            assert np.isfinite(field).all()
        assert state.gains.max() < 1e-12
