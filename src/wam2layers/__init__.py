"""Follow water through the atmosphere, in two layers. These are the functions for your scripts."""

__version__ = "3.3.1"

from wam2layers.analysis.comparison import compare, plot_comparison
from wam2layers.analysis.report import create_report
from wam2layers.analysis.visualization import plot_input, plot_output
from wam2layers.io import load_region, read_input, read_output, write_output
from wam2layers.preprocessing import check_input
from wam2layers.tracking import combine, create_tags, track

__all__ = [
    "check_input",
    "combine",
    "compare",
    "create_report",
    "create_tags",
    "load_region",
    "plot_comparison",
    "plot_input",
    "plot_output",
    "read_input",
    "read_output",
    "track",
    "write_output",
]
