"""Shows what WAM2layers gains when all its parts only talk BMI.

    uv run --extra bmi python demo/demo.py
    uv run --extra bmi python demo/demo.py --eiffel <folder with config-eiffel.yaml>

The first takes about half a minute and uses the test data. The second compares with a
reference run of the Eiffel case (preprocessed_data and output of `main`).
"""

import argparse
import importlib.util
import logging
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import xarray as xr
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "demo"))
warnings.filterwarnings("ignore")

from wam2layers.bmi import compose, coupler  # noqa: E402
from wam2layers.bmi.variables import FLUXES  # noqa: E402
from wam2layers.config import Config  # noqa: E402

REFERENCE = ROOT / "tests" / "test_data" / "verify_output"
PRECIP, EVAP = FLUXES["precip"].name, FLUXES["evap"].name


def title(text):
    print(f"\n{text}\n{'-' * len(text)}", flush=True)


def run(composition, folder):
    """Run it, and return the coupler and the number of seconds."""
    model = coupler.Coupler(composition, folder)
    start = time.perf_counter()
    model.run()
    seconds = time.perf_counter() - start
    model.finalize()
    return model, seconds


def largest_difference(new: Path, reference: Path) -> str:
    """Compare all variables, relative to the largest value of each."""
    worst = 0.0
    with xr.open_dataset(new) as a, xr.open_dataset(reference) as b:
        for name in b.data_vars:
            if not name.endswith("_bnds"):
                largest = float(abs(b[name]).max()) or 1
                difference = float(abs(a[name].astype("f8") - b[name]).max())
                worst = max(worst, difference / largest)
    return f"largest difference with main {worst:.0e}"


def small_cases(work: Path):
    title("1. The test cases, compared with main")
    raw = Config.from_yaml("tests/test_data/config_rhine.yaml")
    raw.preprocessed_data_folder = work / "preprocessed"
    raw.output_folder = work / "rhine"
    _, seconds = run(compose.preprocessing(raw, "ERA5"), work / "components")
    print(f"preprocessing Rhine          {seconds:5.1f} s")
    _, seconds = run(compose.tracking(raw), work / "components")
    file = "backtrack_2022-08-31T00-00.nc"
    difference = largest_difference(work / "rhine" / file, REFERENCE / file)
    print(f"backward, Rhine              {seconds:5.1f} s  {difference}")

    config = Config.from_yaml("tests/test_data/config_west_africa.yaml")
    config.output_folder = work / "west_africa"
    _, seconds = run(compose.tracking(config), work / "components")
    file = "forwardtrack_1979-07-01T23-00.nc"
    difference = largest_difference(work / "west_africa" / file, REFERENCE / file)
    print(f"forward, West Africa         {seconds:5.1f} s  {difference}")
    return config


class Server:
    """A tracker in another process, on this computer."""

    def __init__(self, protocol):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        command = [sys.executable, "-m", "wam2layers.bmi.serve", protocol, str(port)]
        self.address = f"{protocol}://localhost:{port}"
        self.process = subprocess.Popen(
            [*command, compose.PYTHON_ENGINE], stderr=subprocess.DEVNULL
        )
        while True:
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.2)

    def __enter__(self):
        return self.address

    def __exit__(self, *_):
        self.process.terminate()
        self.process.wait()


def build_rust():
    if shutil.which("cargo") is None:
        print("(Rust is not installed, so the compiled engine is skipped)")
        return None
    manifest = ROOT / "engines" / "rust" / "Cargo.toml"
    command = ["cargo", "build", "--release", "-q", "--manifest-path", str(manifest)]
    subprocess.run(command, check=True)
    folder = manifest.parent / "target" / "release"
    return str(next(folder.glob("*wam2layers_engine.*[!d]")))


def engines(config, work, file, reference, protocols=("grpc", "http")):
    title("2. Other engines behind the same interface")

    def report(label, engine):
        _, seconds = run(compose.tracking(config, engine), work / "components")
        difference = largest_difference(config.output_folder / file, reference / file)
        print(f"{label:28} {seconds:5.1f} s  {difference}", flush=True)

    report("Python", compose.PYTHON_ENGINE)
    if library := build_rust():
        report("Rust, through xmipy", library)
    packages = {"grpc": "grpc4bmi", "http": "remotebmi"}
    for protocol in protocols:
        if importlib.util.find_spec(packages[protocol]) is None:
            print(f"({packages[protocol]} is not installed)")
            continue
        with Server(protocol) as address:
            report(f"other process, {packages[protocol]}", address)


def bmi_tester(composition, work):
    title("3. The BMI tester of CSDMS")
    folder = work / "tester"
    coupler.Coupler(composition, folder)
    for name, entry in composition["components"].items():
        command = ["bmi-test", entry["class"], "--root-dir=."]
        result = subprocess.run(
            [*command, f"--config-file={name}.yaml"], cwd=folder, capture_output=True
        )
        print(f"{name:28} {'passes' if result.returncode == 0 else 'FAILS'}")


def recycling(config, work):
    title("4. Coupled to a land surface: tagged rain can evaporate again")
    alone, _ = run(compose.tracking(config), work / "components")
    both, _ = run(compose.with_land(compose.tracking(config)), work / "components")
    for label, model in (("without land", alone), ("with land", both)):
        v = model.components["tracker"].values
        rain = (v["left_lower"] + v["left_upper"]).sum()
        print(f"{label:28} tracked precipitation {rain:8.2f}")
    recycled = both.components["land"].values["recycled"].sum()
    print(f"{'':28} evaporated again      {recycled:8.2f}")
    print("(kg m-2, summed over grid cells)")
    return alone, both


def with_landlab(config, work):
    title("5. Coupled to a model of others: soil moisture from landlab")
    composition = compose.tracking(config)
    grid = coupler.Coupler(composition, work / "components").components["forcing"]
    # landlab has no cells around the outer nodes, so ask for two more rows and columns
    shape = [len(grid.y) + 2, len(grid.x) + 2]
    constants = {
        "rainfall__daily_depth": 0.0,
        "surface__potential_evapotranspiration_rate": 0.0,
        "soil_moisture__initial_saturation_fraction": 0.4,
        "vegetation__cover_fraction": 0.8,
        "vegetation__live_leaf_area_index": 2.0,
        "vegetation__plant_functional_type": 0,
    }
    fields = {k: {"constant": [{"value": v}]} for k, v in constants.items()}
    composition["components"]["soil"] = {
        "class": "landlab_soil:SoilMoistureBMI",
        "config": {
            "soil_moisture": {"Tb": 1.0, "Tr": 0.0},  # hours
            "clock": {"start": 0.0, "stop": 1e9, "step": 3600.0},
            "grid": {"RasterModelGrid": [shape, {"fields": {"cell": fields}}]},
        },
    }
    # kg m-2 s-1 to mm per hour, to mm per day, and back
    demand = "soil.surface__potential_evapotranspiration_rate"
    composition["links"] = [
        {
            "from": f"forcing.{PRECIP}",
            "to": "soil.rainfall__daily_depth",
            "factor": 3600.0,
        },
        {"from": f"forcing.{EVAP}", "to": demand, "factor": 86400.0},
        {
            "from": "soil.surface__evapotranspiration",
            "to": f"tracker.{EVAP}",
            "factor": 1 / 3600,
        },
    ]
    model, seconds = run(composition, work / "components")
    entered = model.components["tracker"].values["entered"].sum()
    alone, _ = run(compose.tracking(config), work / "components")
    reference = alone.components["tracker"].values["entered"].sum()
    print(f"tagged evaporation of ERA5   {reference:8.2f}")
    print(f"tagged evaporation of landlab{entered:8.2f}   ({seconds:.1f} s)")


def eiffel(folder: Path, work: Path):
    # The paths in the file are relative to the folder with the reference
    settings = yaml.safe_load((folder / "config-eiffel.yaml").read_text())
    settings["preprocessed_data_folder"] = folder / "preprocessed_data"
    settings["output_folder"] = work / "eiffel"
    settings["tagging_region"] = folder / settings["tagging_region"]
    config = Config(**settings)
    file = "backtrack_2021-07-01T00-00.nc"
    # http sends numbers as text: that would take hours
    engines(config, work, file, folder / "output", protocols=["grpc"])

    config = config.model_copy(
        update={
            "tracking_direction": "forward",
            "tagging_region": (0, 44, 10, 52),
            "tagging_start_date": config.tracking_start_date,
            "tagging_end_date": config.tracking_start_date.replace(day=5),
        }
    )
    alone, both = recycling(config, work)
    draw(alone, both, ROOT / "demo" / "recycling.png")


def draw(alone, both, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    def rain(model):
        v = model.components["tracker"].values
        return v["left_lower"] + v["left_upper"]

    grid = both.components["forcing"]
    panels = {
        "Rain from what evaporated in the box, first cycle": rain(alone),
        "Extra rain after evaporating again on the way": rain(both) - rain(alone),
    }
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), layout="constrained")
    for ax, (text, field) in zip(axes, panels.items()):
        norm = LogNorm(0.01, 10)
        mesh = ax.pcolormesh(
            grid.x, grid.y, field.clip(1e-9), norm=norm, cmap="Blues", rasterized=True
        )
        ax.plot([0, 10, 10, 0, 0], [44, 44, 52, 52, 44], color="black", lw=1)
        ax.set_title(text, loc="left")
        ax.set_aspect(1.5)
    fig.colorbar(mesh, ax=axes, label="mm in two weeks", extend="both")
    fig.savefig(path, dpi=100)
    print(f"Figure: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eiffel", type=Path, help="folder with a reference run")
    args = parser.parse_args()
    logging.disable(logging.WARNING)

    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        if args.eiffel:
            eiffel(args.eiffel.absolute(), work)
            return
        config = small_cases(work)
        file = "forwardtrack_1979-07-01T23-00.nc"
        engines(config, work, file, REFERENCE)
        bmi_tester(compose.with_land(compose.tracking(config)), work)
        recycling(config, work)
        with_landlab(config, work)


if __name__ == "__main__":
    import os

    os.chdir(ROOT)
    main()
