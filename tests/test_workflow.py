"""Tests for entire workflows."""

from pathlib import Path

import matplotlib.colors
import matplotlib.testing.compare
import numpy
import pytest
import xarray as xr
from click.testing import CliRunner
from matplotlib import pyplot as plt

from wam2layers.analysis.visualization import plot_output
from wam2layers.cli import cli
from wam2layers.config import Config
from wam2layers.io import read_output
from wam2layers.tracking import combine

try:  # Use cartopy if it's available
    import cartopy.feature as cfeature
    from cartopy import crs
except ImportError:
    crs = None
    cfeature = None


CFG_FILE_BACKWARD = Path("tests/test_data/config_rhine.yaml")
CFG_FILE_BACKWARD_PL = Path("tests/test_data/config_rhine_pl.yaml")
CFG_FILE_FORWARD = Path("tests/test_data/config_west_africa.yaml")

REGRESSION_DATA_MODEL_LAYERS = (
    "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
)
REGRESSION_DATA_PRESSURE_LAYERS = (
    "tests/test_data/verify_output/preprocessed_data/2020-01-01_fluxes_storages.nc"
)

PREPROCESSED_VARIABLES = ["precip", "evap", "s", "fx", "fy", "fz"]
STATE_VARIABLES = ["s_track_upper_restart", "s_track_lower_restart", "losses", "gains"]

TOLERANCE = 1e-5  # 0.001 % of the largest value


## First we define fixtures to help us write the tests more concisely
# Temporary directories that are consistent between tests:
@pytest.fixture(scope="session")
def temp_directory(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("data")


@pytest.fixture(scope="session")
def output_dir_backtrack(temp_directory: Path) -> Path:
    output_dir = temp_directory / "output_backtrack"
    output_dir.mkdir()
    return output_dir


@pytest.fixture(scope="session")
def output_dir_forwardtrack(temp_directory: Path) -> Path:
    output_dir = temp_directory / "output_forwardtrack"
    output_dir.mkdir()
    return output_dir


@pytest.fixture(scope="session")
def preprocessed_dir(temp_directory: Path) -> Path:
    return temp_directory / "preprocessed"


@pytest.fixture(scope="session")
def preprocessed_dir_pl(temp_directory: Path) -> Path:
    return temp_directory / "preprocessed_pl"


@pytest.fixture(scope="session")
def figures_directory(temp_directory: Path) -> Path:
    fig_dir = temp_directory / "figures"
    fig_dir.mkdir()
    return fig_dir


@pytest.fixture(scope="session")
def test_config_backward(
    temp_directory: Path, preprocessed_dir: Path, output_dir_backtrack: Path
) -> str:
    """Return the path to the config for the preprocess, backward, and visualize tests.

    The processed and output data folders of this config are modified to use temporary
    directories.
    """
    cfg = Config.from_yaml(CFG_FILE_BACKWARD)
    cfg.preprocessed_data_folder = preprocessed_dir
    cfg.output_folder = output_dir_backtrack
    tmp_config = temp_directory / "config_rhine.yaml"
    cfg.to_file(tmp_config)
    return str(tmp_config)


@pytest.fixture(scope="session")
def test_config_backward_pl(
    temp_directory: Path, preprocessed_dir_pl: Path, output_dir_backtrack: Path
) -> str:
    """Return the path to the config for the preprocess, backward, and visualize tests.

    The processed and output data folders of this config are modified to use temporary
    directories.
    """
    cfg = Config.from_yaml(CFG_FILE_BACKWARD_PL)
    cfg.preprocessed_data_folder = preprocessed_dir_pl
    cfg.output_folder = output_dir_backtrack
    tmp_config = temp_directory / "config_rhine_pl.yaml"
    cfg.to_file(tmp_config)
    return str(tmp_config)


@pytest.fixture(scope="session")
def test_config_forward(
    temp_directory: Path, preprocessed_dir: Path, output_dir_forwardtrack: Path
) -> str:
    """Return the path to the config for the forward tracking test(s).

    The output data folder of this config is modified to use a temporary directory.
    """
    cfg = Config.from_yaml(CFG_FILE_FORWARD)
    cfg.output_folder = output_dir_forwardtrack
    tmp_config = temp_directory / "config_west_africa.yaml"
    cfg.to_file(tmp_config)
    return str(tmp_config)


# CLI runs. Session scope means that these fixtures will only run a single time
@pytest.fixture(scope="session")
def preprocess(test_config_backward: str) -> None:
    runner = CliRunner()
    runner.invoke(
        cli, ["preprocess", "era5", test_config_backward], catch_exceptions=False
    )


@pytest.fixture(scope="session")
def preprocess_pl(test_config_backward_pl: str) -> None:
    runner = CliRunner()
    runner.invoke(
        cli, ["preprocess", "era5", test_config_backward_pl], catch_exceptions=False
    )


@pytest.fixture(scope="session")
def backtrack(test_config_backward: str, preprocess) -> None:
    runner = CliRunner()
    runner.invoke(cli, ["track", test_config_backward], catch_exceptions=False)


@pytest.fixture(scope="session")
def visualize_backward(test_config_backward: str, backtrack) -> None:
    runner = CliRunner()
    runner.invoke(
        cli, ["visualize", "output", test_config_backward], catch_exceptions=False
    )


@pytest.fixture(scope="session")
def visualize_forward(test_config_forward: str, forwardtrack) -> None:
    runner = CliRunner()
    runner.invoke(
        cli, ["visualize", "output", test_config_forward], catch_exceptions=False
    )


@pytest.fixture(scope="session")
def forwardtrack(test_config_forward: str) -> None:
    runner = CliRunner()
    runner.invoke(cli, ["track", test_config_forward], catch_exceptions=False)


def plot_difference(
    expected_output: xr.DataArray, output: xr.DataArray, fpath: Path
) -> None:
    """Plot the difference between the expected output and actual output."""
    if not fpath.parent.exists():
        fpath.parent.mkdir()  # Make figures directory if it does not exist yet

    if crs is not None:
        subplot_kw = dict(projection=crs.PlateCarree())
    else:
        subplot_kw = None

    fig, ax = plt.subplots(
        figsize=(16, 10),
        subplot_kw=subplot_kw,
    )
    (output - expected_output).plot.pcolormesh(
        ax=ax,
        x="longitude",
        cmap="RdBu",
        norm=matplotlib.colors.TwoSlopeNorm(vcenter=0),  # normalize cmap so 0 is center
    )
    if cfeature is not None:
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
        ax.add_feature(cfeature.BORDERS, linestyle="-", linewidth=0.2)

    ax.set_title(
        f"Absolute difference [mm] between expected and actual '{output.name}' values."
    )
    fig.savefig(fpath, dpi=200)


def assert_matches_reference(
    output_path: Path, reference_path: Path, var: str, figures_directory: Path
) -> None:
    """Compare a variable to the reference data, and plot the difference if any."""
    assert output_path.exists()
    output = xr.open_dataset(output_path)[var]
    expected_output = xr.open_dataset(reference_path)[var]

    diff_figure = figures_directory / f"{output_path.stem}_{var}_diff.png"
    atol = TOLERANCE * float(abs(expected_output).max())
    if not numpy.allclose(output, expected_output, 0, atol, equal_nan=True):
        plot_difference(expected_output.sum("time"), output.sum("time"), diff_figure)

    numpy.testing.assert_allclose(
        output.values,
        expected_output.values,
        err_msg=(
            f"Results for {var} are different! Please verify your results. \n"
            f"A difference plot is available under {diff_figure}. \n"
            "If you want to keep the new results and include it in your commit, \n"
            "you can update the reference data with the following command: \n"
            f"`cp {output_path} {reference_path}`"
        ),
        rtol=0,
        atol=atol,
    )


# Tests start now
class TestPreprocess:
    @pytest.fixture(autouse=True)
    def run_preprocess(self, preprocess):
        pass

    @pytest.mark.parametrize("var", PREPROCESSED_VARIABLES)
    def test_preprocess(self, preprocessed_dir: Path, figures_directory: Path, var):
        output_path = preprocessed_dir / "2022-08-31_fluxes_storages.nc"
        assert_matches_reference(
            output_path, REGRESSION_DATA_MODEL_LAYERS, var, figures_directory
        )

    def test_log_file(self, preprocessed_dir):
        log_files = [i for i in preprocessed_dir.glob("wam2layers_*.log")]
        assert len(log_files) >= 1

    def test_config(self, preprocessed_dir):
        config_path = preprocessed_dir / "config_rhine.yaml"
        assert config_path.exists()


class TestPreprocessPl:
    @pytest.fixture(autouse=True)
    def run_preprocess(self, preprocess_pl):
        pass

    @pytest.mark.parametrize("var", PREPROCESSED_VARIABLES)
    def test_preprocess(self, preprocessed_dir_pl: Path, figures_directory: Path, var):
        output_path = preprocessed_dir_pl / "2020-01-01_fluxes_storages.nc"
        assert_matches_reference(
            output_path, REGRESSION_DATA_PRESSURE_LAYERS, var, figures_directory
        )

    def test_log_file(self, preprocessed_dir_pl):
        log_files = [i for i in preprocessed_dir_pl.glob("wam2layers_*.log")]
        assert len(log_files) >= 1

    def test_config(self, preprocessed_dir_pl):
        config_path = preprocessed_dir_pl / "config_rhine_pl.yaml"
        assert config_path.exists()


class TestBacktrack:
    @pytest.fixture(autouse=True)
    def run_backtrack(self, backtrack):
        pass

    @pytest.fixture()
    def output_path(self, output_dir_backtrack: Path):
        return output_dir_backtrack / "backtrack_2022-08-31T18-00.nc"

    @pytest.mark.parametrize("var", ["e_track", "tagged_precip", *STATE_VARIABLES])
    def test_backtrack_result(self, output_path: Path, figures_directory: Path, var):
        reference_path = Path("tests/test_data/verify_output") / output_path.name
        assert_matches_reference(output_path, reference_path, var, figures_directory)

    def test_time_coord(self, output_path: Path):
        expected_time = numpy.datetime64("2022-08-31T18:00:00")
        assert xr.open_dataset(output_path)["time"].to_numpy() == expected_time

    @pytest.mark.parametrize("attr", ("history", "title"))
    def test_dataset_attrs(self, output_path: Path, attr: str):
        output = xr.open_dataset(output_path)
        assert attr in output.attrs

    @pytest.mark.parametrize("attr", ("long_name", "units", "description"))
    def test_variable_attrs(self, output_path: Path, attr: str):
        output = xr.open_dataset(output_path)
        for var in output.data_vars:
            if var not in ["latitude_bnds", "longitude_bnds", "time_bnds"]:
                assert attr in output[var].attrs

    def test_log_file(self, output_dir_backtrack):
        log_files = [i for i in output_dir_backtrack.glob("wam2layers_*.log")]
        assert len(log_files) >= 1

    def test_config(self, output_dir_backtrack):
        config_path = output_dir_backtrack / "config_rhine.yaml"
        assert config_path.exists()


class TestForwardtrack:
    @pytest.fixture(autouse=True)
    def run_forwardtrack(self, forwardtrack):
        pass

    @pytest.fixture()
    def output_path(self, output_dir_forwardtrack: Path):
        return output_dir_forwardtrack / "forwardtrack_1979-07-01T23-00.nc"

    @pytest.mark.parametrize(
        "var", ["p_track_upper", "p_track_lower", "tagged_evap", *STATE_VARIABLES]
    )
    def test_forwardtrack(self, output_path: Path, figures_directory: Path, var):
        reference_path = Path("tests/test_data/verify_output") / output_path.name
        assert_matches_reference(output_path, reference_path, var, figures_directory)

    def test_time_coord(self, output_path: Path):
        expected_time = numpy.datetime64("1979-07-01T23:00:00.00")
        assert xr.open_dataset(output_path)["time"].to_numpy() == expected_time

    @pytest.mark.parametrize("attr", ("history", "title"))
    def test_dataset_attrs(self, output_path: Path, attr: str):
        output = xr.open_dataset(output_path)
        assert attr in output.attrs

    @pytest.mark.parametrize("attr", ("long_name", "units", "description"))
    def test_variable_attrs(self, output_path: Path, attr: str):
        output = xr.open_dataset(output_path)
        for var in output.data_vars:
            if var not in ["latitude_bnds", "longitude_bnds", "time_bnds"]:
                assert attr in output[var].attrs

    def test_log_file(self, output_dir_forwardtrack):
        log_files = [i for i in output_dir_forwardtrack.glob("wam2layers_*.log")]
        assert len(log_files) >= 1

    def test_config(self, output_dir_forwardtrack):
        config_path = output_dir_forwardtrack / "config_west_africa.yaml"
        assert config_path.exists()


class TestVisualize:
    @pytest.fixture(autouse=True)
    def run_visualize(self, visualize_backward, visualize_forward):
        pass

    @pytest.mark.parametrize(
        "config_fixture, output_file, variables, reference_figure",
        [
            (
                "test_config_backward",
                "backtrack_2022-08-31T18-00.nc",
                ["e_track"],
                "cumulative_sources_bw.png",
            ),
            (
                "test_config_forward",
                "forwardtrack_1979-07-01T23-00.nc",
                ["p_track_upper", "p_track_lower"],
                "cumulative_sources_fw.png",
            ),
        ],
        ids=["backward", "forward"],
    )
    def test_output_figure(
        self,
        request,
        figures_directory: Path,
        config_fixture,
        output_file,
        variables,
        reference_figure,
    ):
        """Check the results, then the data in the figure, and then how it looks.

        The first check that fails tells where the problem is.
        """
        config = Config.from_yaml(request.getfixturevalue(config_fixture))
        reference_dir = Path("tests/test_data/verify_output")

        # 1. Are the tracking results correct?
        for var in variables:
            assert_matches_reference(
                config.output_folder / output_file,
                reference_dir / output_file,
                var,
                figures_directory,
            )

        # 2. Does the figure show the sum of all output files?
        files = list(config.output_folder.glob("*track_*.nc"))
        expected_data = sum(
            xr.open_dataset(file)[var].squeeze().values
            for file in files
            for var in variables
        )
        _, ax = plot_output(combine([read_output(file) for file in files]))
        numpy.testing.assert_allclose(
            ax.collections[0].get_array(),
            expected_data,
            rtol=1e-5,
            err_msg=(
                "The figure shows the wrong data! The tracking results are fine, so \n"
                "the problem is in the plotting code."
            ),
        )

        # 3. Does the figure look the same as before?
        figure = config.output_folder / "figures" / "cumulative_sources.png"
        difference = matplotlib.testing.compare.compare_images(
            reference_dir / reference_figure, figure, tol=5
        )
        assert difference is None, (
            "The figure looks different, but the tracking results and the data in the \n"
            "figure are fine. This can be due to a change in the plotting code, or a new \n"
            "version of e.g. matplotlib. It is also expected if you have just updated \n"
            "the reference data of the tracking results. \n"
            f"Please have a look at the new figure: {figure} \n"
            "If it looks good, you can update the reference figure with: \n"
            f"`cp {figure} {reference_dir / reference_figure}`"
        )

    @pytest.mark.parametrize("config", ["test_config_backward", "test_config_forward"])
    def test_report(self, request, config):
        config_file = request.getfixturevalue(config)
        command = ["visualize", "report", config_file]
        CliRunner().invoke(cli, command, catch_exceptions=False)
        page = (Config.from_yaml(config_file).output_folder / "report.html").read_text()
        assert "tagging_region" in page  # all settings are in it

    def test_log_file(self, output_dir_backtrack):
        log_files = [i for i in output_dir_backtrack.glob("wam2layers_*.log")]
        assert len(log_files) >= 2

    def test_config(self, output_dir_backtrack):
        config_path = output_dir_backtrack / "config_rhine.yaml"
        assert config_path.exists()
