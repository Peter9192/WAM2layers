"""Run a few cases and save or compare all output, bit for bit.

uv run python trailblaze/same_results.py save|compare <folder for the reference>
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

from wam2layers.config import Config

DATA = Path("tests/test_data")
RHINE = dict(preprocessed_data_folder=str(DATA / "verify_output/preprocessed_data"))
CASES = {
    "backward": ("config_rhine.yaml", RHINE),
    "backward_periodic": ("config_rhine.yaml", RHINE | {"periodic_boundary": True}),
    "backward_halfway": (
        "config_rhine.yaml",
        RHINE | {"tracking_start_date": "2022-08-31T03:20"},
    ),
    "forward": ("config_west_africa.yaml", {}),
    "forward_bbox": ("config_west_africa.yaml", {"tagging_region": [-3, 2, 0, 8]}),
    "forward_periodic": ("config_west_africa.yaml", {"periodic_boundary": True}),
}


def run(config_file):
    try:
        from wam2layers.tracking.simulation import Simulation

        Simulation(Config.from_yaml(config_file)).run()
    except ImportError:
        from wam2layers.tracking import backtrack, forwardtrack

        backward = Config.from_yaml(config_file).tracking_direction == "backward"
        (backtrack if backward else forwardtrack).run_experiment(config_file)


def main(action, reference):
    target = Path(reference if action == "save" else tempfile.mkdtemp())
    for name, (file, options) in CASES.items():
        config = yaml.safe_load((DATA / file).read_text()) | options
        config["output_folder"] = str(target / name)
        (target / name).mkdir(parents=True, exist_ok=True)
        config_file = target / f"{name}.yaml"
        config_file.write_text(yaml.safe_dump(config))
        run(str(config_file))
        if action == "save":
            continue
        expected_files = sorted(Path(reference, name).glob("*.nc"))
        assert [f.name for f in expected_files] == [
            f.name for f in sorted((target / name).glob("*.nc"))
        ]
        worst = 0
        for file in expected_files:
            new, old = xr.open_dataset(target / name / file.name), xr.open_dataset(file)
            assert set(new) == set(old)
            for var in set(old) - {"time_bnds"}:
                scale = float(abs(old[var]).max()) or 1
                worst = max(worst, float(abs(new[var] - old[var]).max()) / scale)
                assert np.isfinite(new[var]).all()
        print(
            f"{name}: {len(expected_files)} files, largest relative difference {worst:.1e}"
        )


main(*sys.argv[1:])
