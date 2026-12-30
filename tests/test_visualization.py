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


def get_maps(figure):
    """Return the data in each map of a figure."""
    maps = [ax.collections[0].get_array() for ax in figure.axes if ax.get_title("left")]
    plt.close(figure)
    return maps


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

    maps = get_maps(plot_input(wam_input))
    assert len(maps) == 4
    for result, values in zip(maps, expected, strict=True):
        assert values.max() > 0
        np.testing.assert_allclose(result, values, rtol=1e-4, atol=1e-7)


def test_rain_is_what_we_tag(wam_input):
    """The rain in the figure of the input is the rain that the tracking tags."""
    everywhere = xr.ones_like(wam_input.precip[0])
    tags = create_tags(everywhere, wam_input, NOON, EVENING)
    output = track(wam_input, rain=tags)
    rain = get_maps(plot_input(wam_input))[0]
    np.testing.assert_allclose(rain, output.tagged, rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("hours", [3, 5])
def test_combine_averages(wam_input, hours):
    """Periods of the same length, or a different one, give the same as the whole period."""
    wam_input = wam_input.isel(time=slice(0, 11))  # 10 hours
    parts = [slice(0, hours + 1), slice(hours, None)]
    expected = average_input(wam_input)
    result = combine_averages([average_input(wam_input.isel(time=i)) for i in parts])
    assert result.seconds == 36000
    xr.testing.assert_allclose(result, expected, rtol=1e-4)


def test_raw_file():
    """You can also give it a preprocessed file, for a quick look."""
    figure = plot_input(xr.open_dataset(INPUT_FILES.format(date=NOON[:10])))
    assert figure.get_suptitle() == (
        "Input from 2022-08-31 00:00:00 to 2022-08-31 23:00:00"
    )
    plt.close(figure)


def test_arrows(wam_input):
    """They point to where the water goes."""
    north = xr.zeros_like(wam_input.fx)
    west = xr.full_like(north, -100)
    figure = plot_input(wam_input.assign(fx=west, fy=north))
    arrows = figure.axes[3].collections[-1]
    assert (arrows.U < 0).all() and (arrows.V == 0).all()
    plt.close(figure)


@pytest.mark.parametrize(
    ("tag", "title"), [("rain", "evaporated"), ("evaporation", "rained out")]
)
def test_output_figure(wam_input, tag, title):
    """It also takes the output of track, that has two layers and was never in a file."""
    region = load_region([4, 48, 7, 52], wam_input)
    output = track(wam_input, **{tag: region})
    figure = plot_output(output, region)
    assert title in figure.axes[0].get_title("left")
    [found] = get_maps(figure)
    assert found.sum() > 0
    np.testing.assert_allclose(found, output.found.sum("layer"))
