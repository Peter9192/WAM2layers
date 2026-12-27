from types import SimpleNamespace

import numpy as np
import xarray as xr

from wam2layers.utils.profiling import ProgressTracker

CONFIG = SimpleNamespace(tracking_direction="backward", periodic_boundary=False)
GRID = xr.Dataset(coords={"latitude": [1.0, 0, -1], "longitude": [0.0, 1, 2]}).coords


def in_centre(value):
    field = np.zeros((3, 3))
    field[1, 1] = value
    return field


def test_tagging_closure(caplog):
    """The log should account for all moisture: what came in is what went out.

    Moisture comes in by tagging it, or by setting negative storage to zero, which the
    model reports as gained. Here 10 + 2 comes in, and 5 + 4 + 3 goes out or remains.
    """
    output = {
        "tagged_precip": in_centre(10),
        "gains": in_centre(2),
        "e_track": in_centre(5),
        "losses": in_centre(3),
    }
    s_track = np.stack([in_centre(4), in_centre(0)])

    progress_tracker = ProgressTracker(CONFIG, GRID, 0 * s_track)
    with caplog.at_level("INFO"):
        progress_tracker.print_progress("now", output, s_track)

    assert "Gained moisture: 20.00%" in caplog.text
    assert "Tagging closure: 100.00%" in caplog.text


def test_tagging_closure_after_restart(caplog):
    """Tagged moisture that is already in the atmosphere at a restart also came in."""
    output = {
        "tagged_precip": in_centre(2),
        "gains": in_centre(0),
        "e_track": in_centre(3),
        "losses": in_centre(0),
    }
    at_restart = np.stack([in_centre(8), in_centre(0)])
    s_track = np.stack([in_centre(7), in_centre(0)])

    progress_tracker = ProgressTracker(CONFIG, GRID, at_restart)
    with caplog.at_level("INFO"):
        progress_tracker.print_progress("now", output, s_track)

    assert "Tracked moisture: 30.00%" in caplog.text
    assert "Tagging closure: 100.00%" in caplog.text
