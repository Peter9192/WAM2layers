"""Tests for the figures. See test_workflow.py for how they look, and test_tracking_options.py
for the figures of a whole run."""

import numpy as np
import pytest
from matplotlib import pyplot as plt

from wam2layers.analysis.visualization import (
    plot_output,
)
from wam2layers.io import FILE, load_region, read_input
from wam2layers.tracking import track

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
