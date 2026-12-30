"""Tests for the tracking from Python, without files or a config."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from wam2layers.tracking import combine, create_tags, get_budget, track
from wam2layers.utils.grid import get_cell_sizes

DATA = Path("tests/test_data")


@pytest.fixture
def wam_input():
    folder = DATA / "verify_output/preprocessed_data"
    return xr.open_dataset(folder / "2022-08-31_fluxes_storages.nc").load()


@pytest.fixture
def region():
    return xr.open_dataarray(DATA / "region_rhine.nc").drop_vars("time").load()


@pytest.mark.parametrize("tag", ["rain", "evaporation"])
def test_all_water_is_somewhere(wam_input, region, tag):
    output = track(wam_input, **{tag: region})
    kg = (output * get_cell_sizes(output)[0]).sum()
    assert kg.tagged > 0 and kg.found > 0
    goes_out = kg.found + kg.left_domain + kg.lost + kg.in_atmosphere
    np.testing.assert_allclose(goes_out, kg.tagged + kg.gained)


def test_budget(wam_input, region):
    """After a restart, water in the atmosphere at the start also counts as tagged."""
    late, early = wam_input.isel(time=slice(12, 24)), wam_input.isel(time=slice(0, 13))
    restart = track(late, rain=region)
    for output, previous in [
        (restart, None),
        (track(early, rain=region, previous=restart), restart),
        (track(early, rain=0 * region, previous=restart), restart),
    ]:
        budget = get_budget(output, previous)
        gained = budget.pop("gained")
        assert budget["found"] > 0
        np.testing.assert_allclose(sum(budget.values()) - gained, 100)

    nothing = track(late, rain=0 * region)
    assert set(get_budget(nothing).values()) == {0}


@pytest.mark.parametrize("tag, first", [("rain", 1), ("evaporation", 0)])
def test_in_two_parts(wam_input, region, tag, first):
    """Two parts of the day give the same result as the whole day. Backward, the last is first."""
    parts = [wam_input.isel(time=slice(0, 13)), wam_input.isel(time=slice(12, 24))]
    whole = track(wam_input, **{tag: region})
    one = track(parts[first], **{tag: region})
    two = track(parts[1 - first], **{tag: region}, previous=one)

    assert one.found.sum() > 0
    combined = combine([one, two])
    assert (combined.start, combined.end) == (whole.start, whole.end)
    for name in whole.data_vars:
        assert combined[name].attrs == whole[name].attrs
        np.testing.assert_allclose(combined[name], whole[name], atol=1e-12)


def test_tag_each_hour(wam_input, region):
    """A tag can have another value for each interval, with the time where that ends."""
    hours = wam_input.time.dt.hour
    morning, afternoon = region * (hours <= 12), region * (hours > 12)
    whole = track(wam_input, rain=region)
    parts = [track(wam_input, rain=tag) for tag in [morning, afternoon]]

    rain = (wam_input.precip * region * 3600).isel(time=slice(1, 13)).sum("time")
    np.testing.assert_allclose(parts[0].tagged, rain, rtol=1e-5)
    np.testing.assert_allclose(parts[0].tagged + parts[1].tagged, whole.tagged)


def test_create_tags(wam_input, region):
    """Tag from noon to 14:30: two hours, and half of the third. There, tag half of the rain."""
    tags = create_tags(region, wam_input, "2022-08-31T12:00", "2022-08-31T14:30")
    in_region = tags.where(region == 1, drop=True).max(["latitude", "longitude"])
    assert dict(zip(wam_input.time.dt.hour.values, in_region.values)) == {
        **{hour: 0 for hour in range(24)},
        13: 1,
        14: 1,
        15: 0.5,
    }
    assert (tags.where(region == 0, 0) == 0).all()

    rain = (wam_input.precip * region * 3600).sel(time=slice("2022-08-31T13:00", None))
    expected = rain[0] + rain[1] + rain[2] / 2
    output = track(wam_input, rain=tags)
    np.testing.assert_allclose(output.tagged, expected, rtol=1e-5)


def test_moving_region(wam_input, region):
    """Each hour gets the region at the time in the file that is nearest to its middle."""
    other = region.roll(longitude=5)
    times = np.array(["2022-08-31T06", "2022-08-31T09"], "datetime64[ns]")
    moving = xr.concat([region, other], "time").assign_coords(time=times)
    period = ("2022-08-31T00:00", "2022-08-31T23:00")
    tags = create_tags(moving, wam_input, *period).sel(time="2022-08-31")
    # Halfway the two times is 7:30, in the middle of the hour until 8:00. Then we use the last one
    for hour, expected in [(1, region), (7, region), (8, other), (23, other)]:
        np.testing.assert_array_equal(tags.isel(time=hour), expected)


def test_length_of_the_interval(wam_input, region):
    """If the weather stays the same, input for each hour or each 2 hours gives the same result."""
    times = wam_input.time[:3]
    hourly = wam_input.isel(time=[12, 12, 12]).assign_coords(time=times)
    expected = track(hourly, rain=region)
    result = track(hourly.isel(time=[0, 2]), rain=region)
    assert expected.found.sum() > 0
    np.testing.assert_allclose(result.found, expected.found)


def test_around_the_world(wam_input, region):
    """If the longitudes go around the world, the first and last column are neighbours."""
    longitude = np.linspace(-180, 180, 41, endpoint=False)
    tags = xr.ones_like(region)
    wam_input = wam_input.assign_coords(longitude=longitude)
    tags = tags.assign_coords(longitude=longitude)

    result = track(wam_input, rain=tags)
    xr.testing.assert_identical(result, track(wam_input, rain=tags, periodic=True))
    assert result.left_domain[1:-1].sum() == 0
    assert track(wam_input, rain=tags, periodic=False).left_domain[1:-1].sum() > 0


def test_one_direction(wam_input, region):
    for tags in [{}, {"rain": region, "evaporation": region}]:
        with pytest.raises(ValueError, match="either rain"):
            track(wam_input, **tags)


def test_tag_on_another_grid(wam_input, region):
    moved = region.assign_coords(longitude=region.longitude + 1)
    with pytest.raises(ValueError, match="longitude"):
        track(wam_input, rain=moved)


def test_end_before_start(wam_input, region):
    times = wam_input.time.dt.strftime("%Y-%m-%dT%H:%M").values
    with pytest.raises(ValueError, match="before it starts"):
        create_tags(region, wam_input, times[-1], times[0])
