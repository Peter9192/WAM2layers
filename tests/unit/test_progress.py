import numpy as np
import xarray as xr

from wam2layers.utils.profiling import ProgressTracker


def test_tagging_closure(caplog):
    """The log should account for all moisture: what came in is what went out.

    Moisture comes in by tagging it, or by setting negative storage to zero, which the
    model reports as gained. Here 10 + 2 comes in, and 5 + 4 + 3 goes out or remains.
    """
    grid = {"latitude": [1.0, 0.0, -1.0], "longitude": [0.0, 1.0, 2.0]}
    names = ["tagged_precip", "e_track", "gains", "losses"]
    names += ["s_track_upper_restart", "s_track_lower_restart"]
    output = xr.Dataset({name: xr.DataArray(np.zeros((3, 3)), grid) for name in names})
    progress_tracker = ProgressTracker(output)

    centre = {"latitude": 1, "longitude": 1}
    output.tagged_precip[centre] = 10
    output.gains[centre] = 2
    output.e_track[centre] = 5
    output.s_track_lower_restart[centre] = 4
    output.losses[centre] = 3
    with caplog.at_level("INFO"):
        progress_tracker.print_progress("now", output)

    assert "Gained moisture: 20.00%" in caplog.text
    assert "Tagging closure: 100.00%" in caplog.text


def test_tagging_closure_after_restart(caplog):
    """Tagged moisture that is already in the atmosphere at a restart also came in."""
    grid = {"latitude": [1.0, 0.0, -1.0], "longitude": [0.0, 1.0, 2.0]}
    names = ["tagged_precip", "e_track", "gains", "losses"]
    names += ["s_track_upper_restart", "s_track_lower_restart"]
    output = xr.Dataset({name: xr.DataArray(np.zeros((3, 3)), grid) for name in names})

    centre = {"latitude": 1, "longitude": 1}
    output.s_track_lower_restart[centre] = 8
    progress_tracker = ProgressTracker(output)

    output.tagged_precip[centre] = 2
    output.e_track[centre] = 3
    output.s_track_lower_restart[centre] = 7
    with caplog.at_level("INFO"):
        progress_tracker.print_progress("now", output)

    assert "Tracked moisture: 30.00%" in caplog.text
    assert "Tagging closure: 100.00%" in caplog.text
