"""Do BMI tools of others work with our components, as they are?"""

import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from wam2layers.bmi import compose, coupler
from wam2layers.bmi.coupler import create
from wam2layers.bmi.tracker import Tracker
from wam2layers.config import Config

ENGINE = Path("engines/rust")


@pytest.fixture(scope="module")
def composition(tmp_path_factory):
    config = Config.from_yaml("tests/test_data/config_west_africa.yaml")
    config.output_folder = tmp_path_factory.mktemp("output")
    return compose.with_land(compose.tracking(config))


@pytest.fixture(scope="module")
def config_files(composition, tmp_path_factory) -> Path:
    """Let the coupler write the configuration file of each component."""
    folder = tmp_path_factory.mktemp("components")
    coupler.Coupler(composition, folder)
    return folder


@pytest.mark.parametrize("name", ["forcing", "tagging", "land", "tracker", "output"])
def test_bmi_tester(name, composition, config_files):
    pytest.importorskip("bmi_tester")
    component = composition["components"][name]["class"]
    command = ["bmi-test", component, "--root-dir=.", f"--config-file={name}.yaml"]
    result = subprocess.run(command, cwd=config_files, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def assert_same_as_python(other, config_file, tolerance):
    """Give two trackers the same random numbers, and compare after some steps."""
    python = Tracker()
    rng = np.random.default_rng(1)
    for tracker in (python, other):
        tracker.initialize(str(config_file))
    size = python.get_grid_size(0)
    for _ in range(5):
        for key, var in Tracker.inputs.items():
            if key.startswith("s_track"):
                continue
            # Strong winds and small amounts of water, so all limits are used
            low, high = (1, 20) if key.startswith("s_") else (-400, 400)
            if key in ("precip", "evap"):
                low, high = (0, 5e-3)
            if key == "tag":
                low, high = (0, 1)
            values = rng.uniform(low, high, size)
            python.set_value(var.name, values)
            other.set_value(var.name, values)
        python.update()
        other.update()

    v = python.values
    assert v["strongest_limit"][0] < 1
    assert v["losses"][1:-1, 1:-1].max() > 0
    for var in Tracker.outputs.values():
        expected = python.get_value_ptr(var.name)
        dest = np.empty_like(expected)
        other.get_value(var.name, dest)
        np.testing.assert_allclose(dest, expected, rtol=tolerance, atol=1e-12)


@pytest.fixture(scope="module")
def rust_library():
    pytest.importorskip("xmipy")
    if shutil.which("cargo") is None:
        pytest.skip("Rust is not installed")
    manifest = str(ENGINE / "Cargo.toml")
    command = ["cargo", "build", "--release", "-q", "--manifest-path", manifest]
    subprocess.run(command, check=True)
    return next((ENGINE / "target" / "release").glob("*wam2layers_engine.*[!d]"))


@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize("periodic", ["false", "true"])
def test_rust_engine(rust_library, config_files, tmp_path, direction, periodic):
    text = (config_files / "tracker.yaml").read_text()
    text = text.replace("direction: forward", f"direction: {direction}")
    text = text.replace("boundary: false", f"boundary: {periodic}")
    config_file = tmp_path / "tracker.yaml"
    config_file.write_text(text)
    assert_same_as_python(create(str(rust_library)), config_file, 1e-9)


@pytest.mark.parametrize(
    "protocol, package", [("grpc", "grpc4bmi"), ("http", "remotebmi")]
)
def test_in_other_process(protocol, package, config_files):
    pytest.importorskip(package)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    component = "wam2layers.bmi.tracker:Tracker"
    command = [sys.executable, "-m", "wam2layers.bmi.serve", protocol, str(port)]
    server = subprocess.Popen([*command, component], stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.2)
        remote = create(f"{protocol}://localhost:{port}")
        assert_same_as_python(remote, config_files / "tracker.yaml", 0)
    finally:
        server.terminate()
        server.wait()
