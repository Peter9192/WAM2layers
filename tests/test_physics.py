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


def expected_movement(wind, timestep, cell_size, n_steps):
    """Return how far moisture should move and spread, according to theory.

    In each timestep, the upwind scheme moves a fraction of the moisture to the next
    grid cell, and the rest stays behind. For a single drop of water this is a random
    walk: the fraction is the probability that it moves. See the page about numerical
    diffusion in the documentation.

    Returns:
        displacement: average distance in x and y, in grid cells
        covariance: matrix with the variance in x and y on the diagonal, and their
            covariance next to it, in grid cells squared
    """
    px, py = np.array(wind) * timestep / cell_size  # probability to move in x and y
    displacement = n_steps * np.array([px, py])
    covariance = n_steps * np.array(
        [[px * (1 - px), -px * py], [-px * py, py * (1 - py)]]
    )
    return displacement, covariance


def measure_blob(output):
    """Return the mass, the average position and the covariance of tracked moisture."""
    area, _, _ = get_grid_info(output)
    s_track = output.s_track_upper_restart + output.s_track_lower_restart
    mass = (s_track * area[:, None]).values.flatten()
    x, y = np.meshgrid(output.longitude, output.latitude)
    coordinates = np.array([x.flatten(), y.flatten()])

    position = np.average(coordinates, axis=1, weights=mass)
    covariance = np.cov(coordinates, aweights=mass, ddof=0)
    return mass.sum(), position, covariance


@pytest.mark.parametrize(
    "wind", [(10, 0), (0, 10), (7, 7)], ids=["eastward", "northward", "diagonal"]
)
def test_round_trip(wind):
    """Moisture moves with the wind, and returns when tracked back in time.

    It gets smeared out on the way there, and again on the way back. This numerical
    diffusion should be as large as we expect from theory.
    """
    n_steps = 48  # 24 hours
    config = SimpleNamespace(timestep=1800, periodic_boundary=False, kvf=3)

    # A grid with cells of 1 degree, so distances in degrees are also in grid cells
    latitude = xr.DataArray(np.arange(30.0, -31, -1), dims="latitude")
    longitude = xr.DataArray(np.arange(-30.0, 31), dims="longitude")
    grid = xr.Dataset(coords={"latitude": latitude, "longitude": longitude})
    uniform = xr.ones_like(latitude * longitude)
    _, dy, dx = get_grid_info(grid)

    # The same wind everywhere, and no rain, evaporation or vertical exchange
    u, v = wind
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

    # Start with a round blob of tracked moisture in the middle of the grid
    blob = np.exp(-(latitude**2 + longitude**2) / 18)
    totals = ["p_track_upper", "p_track_lower", "e_track"]
    totals += ["tagged_evap", "tagged_precip", "losses", "gains"]
    output = grid.assign({name: 0 * uniform for name in totals})
    output["s_track_upper_restart"] = blob.copy()
    output["s_track_lower_restart"] = blob.copy()

    start_mass, start_position, start_covariance = measure_blob(output)
    # In theory, each way adds the same amount of spread to that of the blob itself
    displacement, covariance_one_way = expected_movement(
        wind, config.timestep, cell_size=dy, n_steps=n_steps
    )

    # Forward: the blob has moved with the wind, and is smeared out
    for _ in range(n_steps):
        forwardtrack.forwardtrack(F, S, S, 0, output, config)
    mass, position, covariance = measure_blob(output)
    np.testing.assert_allclose(mass, start_mass, rtol=1e-5)
    np.testing.assert_allclose(position, start_position + displacement, atol=0.05)
    np.testing.assert_allclose(
        covariance, start_covariance + covariance_one_way, atol=0.15
    )

    # Backward: the blob is back where it started, but smeared out twice
    for _ in range(n_steps):
        backtrack.backtrack(F, S, S, 0, output, config)
    mass, position, covariance = measure_blob(output)
    np.testing.assert_allclose(mass, start_mass, rtol=1e-5)
    np.testing.assert_allclose(position, start_position, atol=0.05)
    np.testing.assert_allclose(
        covariance, start_covariance + 2 * covariance_one_way, atol=0.15
    )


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


@pytest.mark.parametrize(
    "module, direction, expected",
    [
        (forwardtrack, "forward", [("04", "06"), ("06", "12"), ("12", "13")]),
        (backtrack, "backward", [("06", "04"), ("12", "06"), ("13", "12")]),
    ],
    ids=["forward", "backward"],
)
def test_time_bounds(tmp_path, module, direction, expected):
    """The time bounds are the period of the output, also if it is incomplete.

    There is output every 6 hours, but the first and last period are shorter.
    """
    track(
        module.run_experiment,
        tmp_path / direction,
        tracking_direction=direction,
        tracking_start_date="1979-07-01T04:00",
        tracking_end_date="1979-07-01T13:00",
    )
    output = xr.open_mfdataset(str(tmp_path / direction / "*.nc"))
    expected = [[f"1979-07-01T{hour}:00" for hour in period] for period in expected]
    np.testing.assert_array_equal(
        output.time_bnds, np.array(expected, "datetime64[ns]")
    )


@pytest.mark.parametrize(
    "module, direction, tagged",
    [
        (forwardtrack, "forward", "tagged_evap"),
        (backtrack, "backward", "tagged_precip"),
    ],
    ids=["forward", "backward"],
)
def test_tagging_period(tmp_path, module, direction, tagged):
    """Tagging two periods in a row gives as much moisture as tagging them in one go.

    So the timestep where one period ends and the other starts must not count twice.
    """

    def tag(start, end):
        output = track(
            module.run_experiment,
            tmp_path / f"{start}-{end}",
            tracking_direction=direction,
            tracking_start_date="1979-07-01T04:00",
            tracking_end_date="1979-07-01T08:00",
            tagging_start_date=f"1979-07-01T{start}:00",
            tagging_end_date=f"1979-07-01T{end}:00",
        )
        return output[tagged]

    in_one_go = tag("04", "08")
    assert in_one_go.sum() > 0
    in_two_parts = tag("04", "06") + tag("06", "08")
    np.testing.assert_allclose(in_two_parts, in_one_go, rtol=1e-5)


@pytest.mark.parametrize(
    "module, direction, tagged, source",
    [
        (forwardtrack, "forward", "tagged_evap", "evap"),
        (backtrack, "backward", "tagged_precip", "precip"),
    ],
    ids=["forward", "backward"],
)
def test_rain_and_evaporation_per_hour(tmp_path, module, direction, tagged, source):
    """All rain or evaporation of an hour is used, and in the right hour.

    The input at 06:00 is the average between 05:00 and 06:00.
    """
    config = yaml.safe_load(CONFIG_FILE.read_text())
    folder = Path(config["preprocessed_data_folder"])
    data = xr.open_dataset(folder / "1979-07-01_fluxes_storages.nc")
    hours = data[source].sel(time=slice("1979-07-01T05:00", "1979-07-01T06:00"))
    assert not np.allclose(hours[0], hours[1], rtol=0.01)

    output = track(
        module.run_experiment,
        tmp_path / direction,
        tracking_direction=direction,
        tagging_region=[-180, -80, 180, 80],
        tracking_start_date="1979-07-01T04:00",
        tracking_end_date="1979-07-01T06:00",
        tagging_start_date="1979-07-01T04:00",
        tagging_end_date="1979-07-01T06:00",
    )
    np.testing.assert_allclose(output[tagged], hours.sum("time") * 3600, rtol=1e-4)
