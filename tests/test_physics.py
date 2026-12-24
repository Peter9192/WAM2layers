"""Tests for the physics of the tracking, with cases where we know what should happen."""

from itertools import pairwise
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
    Numerical diffusion makes no difference: both directions move the same kg between
    the same cells, so they are smeared out equally.

    The two are not exactly equal, because water appears and vanishes in ERA5 without a
    cause, and the directions treat that differently. This adds up along the way, so A
    and B are close together on purpose. Over long distances the difference is larger:
    see "Forward and backward don't agree" in docs/exploration.md.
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


def idealized(folder, latitude, longitude, hours, **variables):
    """Write input for the tracking with the same weather everywhere.

    Each variable is a number, or an array with a value for each hour, including the
    first and last. Those that are not given are zero.
    """
    times = xr.date_range("2000-01-01", periods=hours + 1, freq="1h")
    coords = {"time": times, "latitude": latitude, "longitude": longitude}
    data = xr.Dataset(coords=coords)
    zero = xr.DataArray(0.0, coords, dims=list(coords))
    names = ["s_upper", "s_lower", "fx_upper", "fx_lower", "fy_upper", "fy_lower"]
    for name in [*names, "precip", "evap"]:
        values = np.broadcast_to(variables.get(name, 0.0), hours + 1)
        data[name] = zero + xr.DataArray(values, dims="time")

    start, end = times[0].isoformat(), times[-1].isoformat()
    folder.mkdir()
    for day, data_of_day in data.groupby("time.date"):
        data_of_day.to_netcdf(folder / f"{day}_fluxes_storages.nc")
    return {
        "preprocessed_data_folder": str(folder),
        "tracking_start_date": start,
        "tracking_end_date": end,
        "tagging_start_date": start,
        "tagging_end_date": end,
    }


def track_idealized(direction, output_folder, **options):
    """Return the output, with the same names for tagged and found in both directions."""
    module = forwardtrack if direction == "forward" else backtrack
    options["tracking_direction"] = direction
    output = track(module.run_experiment, output_folder, **options)
    if direction == "forward":
        found = output.p_track_lower + output.p_track_upper
        return output.assign(tagged=output.tagged_evap, found=found)
    return output.assign(tagged=output.tagged_precip, found=output.e_track)


def expected_in_column(direction, s_lower, s_upper, evap, precip, kvf):
    """Return which part of the tagged moisture is found again in a column of still air.

    There is a number for each layer, because the total doesn't depend on the mixing.
    All moisture that enters the column is tagged. Arguments are the moisture in the
    layers at the start and end of each timestep, and evaporation, rain per timestep.
    """
    lower, upper = 0, 1
    storages = np.stack([s_lower, s_upper], axis=1)
    tag = np.zeros(2)  # tagged moisture in the lower and upper layer
    tagged, found = 0, np.zeros(2)

    steps = list(pairwise(storages))
    for start, end in steps if direction == "forward" else reversed(steps):
        # Rain comes from both layers, and evaporation goes into the lower one
        rain = precip * start / start.sum()
        evaporation = np.array([evap, 0])

        # What the upper layer gains or rains out must come from below. If the column as
        # a whole doesn't close, both layers get a share of the difference.
        unexplained = (end - start).sum() - (evap - precip)
        share = unexplained * end[upper] / end.sum()
        upward = end[upper] - start[upper] + rain[upper] - share

        if direction == "forward":
            before, enters, leaves = start, evaporation, rain
        else:  # everything goes the other way
            before, enters, leaves, upward = end, rain, evaporation, -upward

        fraction = tag / before
        moves_up = upward * fraction[lower if upward > 0 else upper]
        moves_up += kvf * abs(upward) * (fraction[lower] - fraction[upper])  # mixing
        tagged += enters.sum()
        found += leaves * fraction
        tag = tag + enters - leaves * fraction + np.array([-moves_up, moves_up])
    return found / tagged


@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize(
    "s_lower, s_upper, evap, precip",
    [
        ((20, 20), (10, 10), 1, 1),
        ((20, 14), (10, 16), 0.5, 0.5),
        ((20, 26), (10, 4), 0.5, 0.5),
        ((20, 20), (10, 10), 0.5, 1),
    ],
    ids=["steady", "moisture rises", "moisture sinks", "moisture appears"],
)
def test_column(tmp_path, direction, s_lower, s_upper, evap, precip):
    """Without wind, only rain, evaporation and vertical exchange matter.

    The storages (kg m-2) change gradually from the first to the second number. Rain and
    evaporation are in kg m-2 per hour. "Moisture appears" has more rain than evaporation,
    but just as much moisture in the end. That also happens in reanalysis data.
    """
    hours, steps_per_hour, kvf = 12, 6, 3
    period = idealized(
        tmp_path / "input",
        latitude=[1, 0, -1],
        longitude=[-1, 0, 1],
        hours=hours,
        s_lower=np.linspace(*s_lower, hours + 1),
        s_upper=np.linspace(*s_upper, hours + 1),
        evap=evap / 3600,
        precip=precip / 3600,
    )
    output = track_idealized(
        direction,
        tmp_path / "output",
        tagging_region=[-1, -1, 1, 1],
        timestep=3600 // steps_per_hour,
        kvf=kvf,
        **period,
    )

    expected = expected_in_column(
        direction,
        s_lower=np.linspace(*s_lower, hours * steps_per_hour + 1),
        s_upper=np.linspace(*s_upper, hours * steps_per_hour + 1),
        evap=evap / steps_per_hour,
        precip=precip / steps_per_hour,
        kvf=kvf,
    )
    output = output.sel(latitude=0, longitude=0)  # there is no tracking along the edge
    if direction == "forward":
        found = [output.p_track_lower, output.p_track_upper]
    else:
        found = [output.e_track, 0]  # evaporation only comes from the lower layer
    result = np.array(found) / output.tagged.item()
    np.testing.assert_allclose(result, expected, rtol=0.005)


def expected_distance(wind, timestep, cell_size, residence_time):
    """Return how far moisture travels on average between evaporation and rain, in m.

    On average, moisture stays in the air for the residence time: the amount of moisture
    divided by the rain. This doesn't depend on the mixing between the layers.

    The model lets the wind move at most half of the moisture in a cell per timestep, to
    prevent that storages become negative. So a storm carries it less far.
    """
    move = np.array(wind) * timestep
    fraction_that_leaves = (np.abs(move) / cell_size).sum()
    move = move * min(1, 0.5 / fraction_that_leaves)
    return move * residence_time / timestep


@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize(
    "wind",
    [(10, 0), (-10, 0), (0, 10), (0, -10), (200, -200)],
    ids=["eastward", "westward", "northward", "southward", "storm"],
)
def test_distance(tmp_path, direction, wind):
    """Moisture rains out downwind, and its sources are upwind, at a known distance."""
    u, v = wind
    residence_time, timestep = 3 * 3600, 1800
    s_upper, s_lower = 5, 15
    rain = (s_upper + s_lower) / residence_time

    # The spacing differs, because many climate models have that too
    latitude, longitude = np.arange(10, -11, -1.0), np.arange(-10, 10.1, 0.5)
    period = idealized(
        tmp_path / "input",
        latitude,
        longitude,
        hours=24,
        s_upper=s_upper,
        s_lower=s_lower,
        fx_upper=s_upper * u,
        fx_lower=s_lower * u,
        fy_upper=s_upper * v,
        fy_lower=s_lower * v,
        precip=rain,
        evap=rain,
    )
    # Tag one cell in the first hour of the tracking, which is the last one if we go back
    if direction == "forward":
        period["tagging_end_date"] = "2000-01-01T01:00"
    else:
        period["tagging_start_date"] = "2000-01-01T23:00"
    output = track_idealized(
        direction,
        tmp_path / "output",
        tagging_region=[-0.1, -0.1, 0.1, 0.1],
        timestep=timestep,
        **period,
    )

    area, dy, dx = get_grid_info(output)
    found, tagged = output.found * area[:, None], output.tagged * area[:, None]
    np.testing.assert_allclose(found.sum(), tagged.sum(), rtol=0.01)

    metres_per_degree = dy  # the cells are 1 degree from south to north
    position = [
        (found * found[x]).sum() / found.sum() for x in ("longitude", "latitude")
    ]
    cell_size = np.array([0.5, 1.0]) * metres_per_degree
    expected = expected_distance(wind, timestep, cell_size, residence_time)
    if direction == "backward":
        expected = -expected
    distance = np.array(position) * metres_per_degree
    # About 1% is missing: the last bit is still in the air, or left the grid
    np.testing.assert_allclose(distance, expected, atol=0.02 * np.abs(expected).max())


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_around_the_world(tmp_path, direction):
    """Crossing the edge of a periodic grid is the same as crossing the middle."""
    longitude = np.arange(-180, 180, 5.0)
    period = idealized(
        tmp_path / "input",
        latitude=[10, 5, 0, -5, -10],
        longitude=longitude,
        hours=12,
        s_upper=5,
        s_lower=15,
        fx_upper=5 * 30,
        fx_lower=15 * 30,
        precip=1 / 3600,
        evap=1 / 3600,
    )

    def track_from(west, east):
        return track_idealized(
            direction,
            tmp_path / f"output_{west}",
            tagging_region=[west, -5, east, 5],
            periodic_boundary=True,
            timestep=3600,
            **period,
        )

    across_the_middle = track_from(-5, 0).found
    output = track_from(175, -180)
    across_the_edge = output.found

    assert across_the_edge.sel(longitude=[-180, 175]).min("longitude").max() > 0
    half_way_round = len(longitude) // 2
    np.testing.assert_allclose(
        across_the_edge.roll(longitude=half_way_round), across_the_middle, rtol=1e-4
    )
    assert output.losses.sum() == 0
