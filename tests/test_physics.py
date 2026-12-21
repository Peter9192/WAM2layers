"""Tests for the physics of the tracking, with cases where we know what should happen."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from wam2layers.config import Config
from wam2layers.tracking.core import Grid, face_fluxes, move
from wam2layers.tracking.simulation import Simulation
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


def measure_blob(s_track, latitude, longitude, area):
    """Return the mass, the average position and the covariance of tracked moisture."""
    mass = (s_track.sum(axis=0) * area).flatten()
    x, y = np.meshgrid(longitude, latitude)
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
    timestep = 1800  # seconds

    # A grid with cells of 1 degree, so distances in degrees are also in grid cells
    latitude, longitude = np.arange(30.0, -31, -1), np.arange(-30.0, 31)
    grid = xr.Dataset(coords={"latitude": latitude, "longitude": longitude})
    area, dy, dx = get_grid_info(grid)
    area = area[:, np.newaxis]

    # The same wind everywhere, and no rain, evaporation or vertical exchange
    u, v = wind
    uniform = np.ones((latitude.size, longitude.size))
    s_total = np.array([20 * uniform, 10 * uniform])  # lower and upper layer
    grid = Grid.create(area, dx, dy, uniform.shape)
    fx, fy = face_fluxes(s_total * u, s_total * v, grid)
    constants = dict(s_start=s_total, s_end=s_total, source=0, sink=0 * s_total)
    constants |= dict(grid=grid, dt=timestep, kvf=3)

    # Start with a round blob of tracked moisture in the middle of the grid
    x, y = np.meshgrid(longitude, latitude)
    blob = np.exp(-(x**2 + y**2) / 18)
    s_track = np.array([blob, blob])

    start_mass, start_position, start_covariance = measure_blob(
        s_track, latitude, longitude, area
    )
    # In theory, each way adds the same amount of spread to that of the blob itself
    displacement, covariance_one_way = expected_movement(
        wind, timestep, cell_size=dy, n_steps=n_steps
    )

    # Forward: the blob has moved with the wind, and is smeared out
    for _ in range(n_steps):
        s_track, *_ = move(s_track, fx=fx, fy=fy, fz=0 * uniform, **constants)
    mass, position, covariance = measure_blob(s_track, latitude, longitude, area)
    np.testing.assert_allclose(mass, start_mass, rtol=1e-5)
    np.testing.assert_allclose(position, start_position + displacement, atol=0.05)
    np.testing.assert_allclose(
        covariance, start_covariance + covariance_one_way, atol=0.15
    )

    # Backward: the blob is back where it started, but smeared out twice
    for _ in range(n_steps):
        s_track, *_ = move(s_track, fx=-fx, fy=-fy, fz=0 * uniform, **constants)
    mass, position, covariance = measure_blob(s_track, latitude, longitude, area)
    np.testing.assert_allclose(mass, start_mass, rtol=1e-5)
    np.testing.assert_allclose(position, start_position, atol=0.05)
    np.testing.assert_allclose(
        covariance, start_covariance + 2 * covariance_one_way, atol=0.15
    )


@pytest.mark.parametrize("scheme", ["minmod", "van_leer", "mc", "superbee", "mpdata"])
def test_limiters_spread_less(scheme):
    """With a flux limiter or MPDATA, a smooth blob comes back much less smeared out.

    It still conserves mass, and creates no new peaks: the tracked fraction stays
    between 0 and what it was at the start. In a diagonal wind it isn't stretched
    across the wind either, which happens if the corrections in x and y are applied at
    the same time (upwind: covariance -1.25 cells^2).

    A tiny part reaches the edge of the grid, where it counts as losses (MPDATA: 1e-10
    of the blob, upwind 1e-9), so the mass check adds those.
    """
    latitude, longitude = np.arange(30.0, -31, -1), np.arange(-30.0, 31)
    grid = xr.Dataset(coords={"latitude": latitude, "longitude": longitude})
    area, dy, dx = get_grid_info(grid)
    area = area[:, np.newaxis]
    uniform = np.ones((latitude.size, longitude.size))
    s_total = np.array([20 * uniform, 10 * uniform])
    grid = Grid.create(area, dx, dy, uniform.shape)
    fx, fy = face_fluxes(s_total * 7, s_total * 7, grid)  # diagonal wind of 7 m/s
    constants = dict(s_start=s_total, s_end=s_total, source=0, sink=0 * s_total)
    constants |= dict(grid=grid, dt=1800, kvf=3, scheme=scheme)

    x, y = np.meshgrid(longitude, latitude)
    s_track = 0.5 * s_total * np.exp(-(x**2 + y**2) / 18)
    start_mass, _, start_covariance = measure_blob(s_track, latitude, longitude, area)
    lost = 0
    for direction in [1, -1]:
        for _ in range(48):
            s_track, _, losses, _ = move(
                s_track,
                fx=direction * fx,
                fy=direction * fy,
                fz=0 * uniform,
                **constants,
            )
            lost += (losses * area).sum()

    mass, position, covariance = measure_blob(s_track, latitude, longitude, area)
    _, upwind_one_way = expected_movement((7, 7), 1800, cell_size=dy, n_steps=48)
    added = np.diag(covariance - start_covariance)
    np.testing.assert_allclose(mass + lost, start_mass, rtol=1e-12)
    np.testing.assert_allclose(position, 0, atol=0.05)
    assert (added < 2 * np.diag(upwind_one_way) / 3).all()
    assert abs(covariance - start_covariance)[0, 1] < 0.05
    assert 0 <= (s_track / s_total).min() and (s_track / s_total).max() <= 0.5
    assert lost < 1e-9 * start_mass


def track(output_folder, **options):
    """Run the West Africa case with other options and return the total output."""
    config = yaml.safe_load(CONFIG_FILE.read_text())
    config["tagging_end_date"] = config["tracking_end_date"]
    config["output_folder"] = str(output_folder)
    config.update(options)

    config_file = output_folder.with_suffix(".yaml")
    config_file.write_text(yaml.safe_dump(config))
    Simulation(Config.from_yaml(config_file)).run()
    output = xr.open_mfdataset(
        str(output_folder / "*.nc"),
        data_vars="minimal",
        coords="minimal",
        compat="override",
    )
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
        tmp_path / "forward",
        tracking_direction="forward",
        tagging_region=A,
    )
    backward = track(
        tmp_path / "backward",
        tracking_direction="backward",
        tagging_region=B,
    )

    rain_in_B = total_in_region(forward.p_track_upper + forward.p_track_lower, B)
    evaporation_in_A = total_in_region(backward.e_track, A)
    assert rain_in_B > 0
    np.testing.assert_allclose(evaporation_in_A, rain_in_B, rtol=0.01)
