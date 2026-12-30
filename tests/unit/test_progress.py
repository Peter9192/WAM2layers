import numpy as np
import pytest
import xarray as xr

from wam2layers.tracking import get_budget

# Mostly far from the edges, where water leaves the domain
CENTRE, EDGE = (1, 1), (0, 1)


def make_output(edge_losses=0, **values):
    """Return output with one value for each variable, in the centre of the grid."""
    grid = {"time": [0], "latitude": [1.0, 0, -1], "longitude": [0.0, 1, 2]}
    fields = {}
    for name, value in ({"losses": 0} | values).items():
        fields[name] = (tuple(grid), np.zeros((1, 3, 3)))
        fields[name][1][0, *CENTRE] = value
    fields["losses"][1][0, *EDGE] = edge_losses
    return xr.Dataset(fields, grid)


def test_all_water_is_somewhere():
    """What came in is what went out.

    Water comes in by tagging it, or by setting negative amounts to zero, which we call
    gained. Here 10 + 2 comes in, and 5 + 4 + 1 + 2 goes out or remains. At the edge, the cells
    are a tiny bit smaller.
    """
    output = make_output(
        tagged_precip=10,
        gains=2,
        e_track=5,
        s_track_lower_restart=1,
        s_track_upper_restart=3,
        losses=2,
        edge_losses=1,
    )
    expected = {
        "found": 50,
        "in the air": 40,
        "left the domain": 10,
        "lost": 20,
        "gained": 20,
    }
    assert get_budget(output) == pytest.approx(expected, rel=1e-3)


def test_restart():
    """Tagged water that is already in the air at a restart also came in."""
    before = make_output(s_track_lower_restart=8, s_track_upper_restart=0)
    output = make_output(tagged_evap=2, p_track_lower=1, p_track_upper=2)
    assert get_budget(output, before)["found"] == pytest.approx(30)


def test_nothing_tagged_yet():
    assert set(get_budget(make_output(tagged_evap=0)).values()) == {0}
