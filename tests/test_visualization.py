"""Tests for the figures. See test_workflow.py for how they look, and test_tracking_options.py
for the figures of a whole run."""

import numpy as np
import pytest
import xarray as xr
from matplotlib import pyplot as plt

from wam2layers.analysis.visualization import (
    average_input,
    combine_averages,
    plot_input,
    plot_output,
)
from wam2layers.io import FILE, load_region, read_input
from wam2layers.tracking import create_tags, track

INPUT_FILES = f"tests/test_data/verify_output/preprocessed_data/{FILE}"
NOON, EVENING = "2022-08-31T12:00", "2022-08-31T23:00"


@pytest.fixture
def wam_input():
    return read_input(INPUT_FILES, NOON, EVENING)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def get_data(ax):
    """Return the data in a map."""
    return ax.collections[0].get_array()


def test_input_figure(wam_input):
    """It shows the total of rain and evaporation, and the average water and transport."""
    # Averages over the interval that ends at each time, so that of 12:00 is not included
    hours = xr.open_dataset(INPUT_FILES.format(date=NOON[:10])).isel(time=slice(13, 24))
    fx, fy = (hours[name].sum("layer").mean("time") for name in ["fx", "fy"])
    water = wam_input.s.sum("layer")
    expected = [
        hours.precip.sum("time") * 3600,
        hours.evap.sum("time") * 3600,
        (water.sum("time") - (water[0] + water[-1]) / 2) / 11,
        np.sqrt(fx**2 + fy**2),
    ]

    _, axes = plot_input(wam_input, NOON, EVENING)
    for ax, values in zip(axes, expected, strict=True):
        assert values.max() > 0
        np.testing.assert_allclose(get_data(ax), values, rtol=1e-4, atol=1e-7)


def test_rain_is_what_we_tag(wam_input):
    """The rain in the figure of the input is the rain that the tracking tags."""
    everywhere = xr.ones_like(wam_input.precip[0])
    tags = create_tags(everywhere, wam_input, NOON, EVENING)
    output = track(wam_input, rain=tags)
    _, axes = plot_input(wam_input, NOON, EVENING)
    np.testing.assert_allclose(get_data(axes[0]), output.tagged, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("hours", [3, 5])
def test_combine_averages(wam_input, hours):
    """Periods of the same length, or a different one, give the same as the whole period."""
    wam_input = wam_input.isel(time=slice(0, 11))  # 10 hours
    parts = [slice(0, hours + 1), slice(hours, None)]
    expected = average_input(wam_input)
    result = combine_averages([average_input(wam_input.isel(time=i)) for i in parts])
    assert result.seconds == 36000
    xr.testing.assert_allclose(result, expected, rtol=1e-4)


def test_period(wam_input):
    """Any period in a preprocessed file gives the same as reading only that period."""
    whole_day = xr.open_dataset(INPUT_FILES.format(date=NOON[:10]))
    figure, axes = plot_input(whole_day, NOON, EVENING)
    _, expected = plot_input(wam_input, NOON, EVENING)
    assert figure.get_suptitle() == (
        "Input from 2022-08-31 12:00:00 to 2022-08-31 23:00:00"
    )
    for ax, same in zip(axes, expected, strict=True):
        np.testing.assert_allclose(get_data(ax), get_data(same), rtol=1e-4, atol=1e-7)


def test_part_of_an_interval(wam_input):
    """Half an hour has half of the rain in that hour."""
    _, hour = plot_input(wam_input, "2022-08-31T14:00", "2022-08-31T15:00")
    _, half = plot_input(wam_input, "2022-08-31T14:30", "2022-08-31T15:00")
    assert get_data(hour[0]).max() > 0
    np.testing.assert_allclose(get_data(half[0]), get_data(hour[0]) / 2, rtol=1e-5)


def test_period_outside_the_input(wam_input):
    """Stop, instead of showing less than you ask for."""
    with pytest.raises(ValueError, match="can't be used from"):
        plot_input(wam_input, "2022-08-31T06:00", EVENING)


def test_arrows(wam_input):
    """They point to where the water goes."""
    north = xr.zeros_like(wam_input.fx)
    west = xr.full_like(north, -100)
    _, axes = plot_input(wam_input.assign(fx=west, fy=north), NOON, EVENING)
    arrows = axes[3].collections[-1]
    assert (arrows.U < 0).all() and (arrows.V == 0).all()


@pytest.mark.parametrize(
    ("tag", "title"), [("rain", "evaporated"), ("evaporation", "rained out")]
)
def test_output_figure(wam_input, tag, title):
    """It also takes the output of track, that has two layers and was never in a file."""
    region = load_region([4, 48, 7, 52], wam_input)
    output = track(wam_input, **{tag: region})
    _, ax = plot_output(output, region)
    assert title in ax.get_title("left")
    assert get_data(ax).sum() > 0
    np.testing.assert_allclose(get_data(ax), output.found.sum("layer"))
