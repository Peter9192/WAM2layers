"""Tests for the physics of the tracking, with cases where we know what should happen."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml

from wam2layers.tracking import backtrack, forwardtrack
from wam2layers.utils.grid import get_grid_info

CONFIG_FILE = Path("tests/test_data/config_west_africa.yaml")


@pytest.mark.parametrize("u, v", [(10, 0), (0, 10)], ids=["eastward", "northward"])
def test_round_trip(u, v):
    """Moisture moves with the wind, and returns when tracked back in time.

    It does get smeared out on the way, so compare the total mass and the centre of
    mass instead of the whole field.
    """
    config = SimpleNamespace(timestep=1800, periodic_boundary=False, kvf=3)
    latitude = xr.DataArray(np.arange(30.0, -31, -1), dims="latitude")
    longitude = xr.DataArray(np.arange(-30.0, 31), dims="longitude")
    grid = xr.Dataset(coords={"latitude": latitude, "longitude": longitude})
    uniform = xr.ones_like(latitude * longitude)
    area, dy, dx = get_grid_info(grid)

    S = grid.assign(s_upper=10 * uniform, s_lower=20 * uniform)
    F = grid.assign(
        fx_upper=S.s_upper * u * dy,
        fx_lower=S.s_lower * u * dy,
        fy_upper=S.s_upper * v * dx,
        fy_lower=S.s_lower * v * dx,
        f_vert=0 * uniform,
        precip=0 * uniform,
        evap=0 * uniform,
    )
    blob = np.exp(-(latitude**2 + longitude**2) / 18)
    totals = ["p_track_upper", "p_track_lower", "e_track"]
    totals += ["tagged_evap", "tagged_precip", "losses", "gains"]
    output = grid.assign({name: 0 * uniform for name in totals})
    output["s_track_upper_restart"] = blob.copy()
    output["s_track_lower_restart"] = blob.copy()

    def mass_and_centre():
        s_track = output.s_track_upper_restart + output.s_track_lower_restart
        mass = s_track * area[:, None]
        total = mass.sum()
        centre = (mass * longitude).sum() / total, (mass * latitude).sum() / total
        return total, centre

    start_mass, start = mass_and_centre()
    for _ in range(48):  # 24 hours
        forwardtrack.forwardtrack(F, S, S, 0, output, config)
    halfway_mass, halfway = mass_and_centre()
    for _ in range(48):
        backtrack.backtrack(F, S, S, 0, output, config)
    end_mass, end = mass_and_centre()

    degrees = 24 * 3600 / 111_000  # travelled in 24 hours with a wind of 1 m/s
    np.testing.assert_allclose(halfway, (u * degrees, v * degrees), atol=0.05)
    np.testing.assert_allclose(end, start, atol=0.05)
    np.testing.assert_allclose([halfway_mass, end_mass], start_mass, rtol=1e-5)


def track(run_experiment, output_folder, **options):
    """Run the West Africa case with other options and return the total output."""
    config = yaml.safe_load(CONFIG_FILE.read_text())
    config["tagging_end_date"] = config["tracking_end_date"]
    config["output_folder"] = str(output_folder)
    config.update(options)

    config_file = output_folder.with_suffix(".yaml")
    config_file.write_text(yaml.safe_dump(config))
    run_experiment(str(config_file))
    output = xr.open_mfdataset(str(output_folder / "*.nc"))
    return output.drop_vars("time_bnds").sum("time").load()


def total_in_region(field, region):
    west, south, east, north = region
    area = xr.DataArray(get_grid_info(field)[0], {"latitude": field.latitude})
    in_region = {"longitude": slice(west, east), "latitude": slice(north, south)}
    return (field * area).sel(in_region).sum().item()


def test_forward_and_backward_agree(tmp_path):
    """Rain in B that came from A is the same, whether we track from A or from B.

    This checks all processes together: wind, vertical exchange, rain and evaporation.
    The two are not exactly equal, because the errors of the numerical scheme differ.
    """
    A = [-3, 2, -0.25, 8]  # west, south, east, north
    B = [0, 2, 3, 8]  # next to A, on the east side

    forward = track(
        forwardtrack.run_experiment,
        tmp_path / "forward",
        tracking_direction="forward",
        tagging_region=A,
    )
    backward = track(
        backtrack.run_experiment,
        tmp_path / "backward",
        tracking_direction="backward",
        tagging_region=B,
    )

    rain_in_B = total_in_region(forward.p_track_upper + forward.p_track_lower, B)
    evaporation_in_A = total_in_region(backward.e_track, A)
    assert rain_in_B > 0
    np.testing.assert_allclose(evaporation_in_A, rain_in_B, rtol=0.01)
