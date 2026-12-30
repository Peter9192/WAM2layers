import numpy as np
import xarray as xr

from wam2layers.utils.profiling import ProgressTracker

GRID = xr.Dataset(coords={"latitude": [1.0, 0, -1], "longitude": [0.0, 1, 2]}).coords


def in_centre(value):
    field = np.zeros((3, 3))
    field[1, 1] = value
    return field


def test_tagging_closure(tmp_path, caplog):
    """The log should account for all moisture: what came in is what went out.

    Moisture comes in by tagging it, or by setting negative storage to zero, which the
    model reports as gained. Here 10 + 2 comes in, and 5 + 4 + 3 goes out or remains.
    """
    totals = {
        "tagged": in_centre(10),
        "gained": in_centre(2),
        "found": in_centre(5),
        "left": in_centre(1),
        "lost": in_centre(2),
    }
    tag = np.stack([in_centre(4), in_centre(0)])

    progrestager = ProgressTracker(0 * tag, GRID, tmp_path)
    with caplog.at_level("INFO"):
        progrestager.print_progress("now", totals, tag)

    assert "Gained moisture: 20.00%" in caplog.text
    assert "Tagging closure: 100.00%" in caplog.text


def test_tagging_closure_after_restart(tmp_path, caplog):
    """Tagged moisture that is already in the atmosphere at a restart also came in."""
    totals = {
        "tagged": in_centre(2),
        "gained": in_centre(0),
        "found": in_centre(3),
        "left": in_centre(0),
        "lost": in_centre(0),
    }
    at_restart = np.stack([in_centre(8), in_centre(0)])
    tag = np.stack([in_centre(7), in_centre(0)])

    progrestager = ProgressTracker(at_restart, GRID, tmp_path)
    with caplog.at_level("INFO"):
        progrestager.print_progress("now", totals, tag)

    assert "Tracked moisture: 30.00%" in caplog.text
    assert "Tagging closure: 100.00%" in caplog.text
