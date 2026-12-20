"""Measure the effect of the time of rain and evaporation (#360).

ERA5 rain and evaporation at 12:00 are totals from 11:00 to 12:00. The model uses them as
values at 12:00, and interpolates. Instead, use the total of the hour that we are in.
This also holds for CMIP, where the averages get the label of the end of the 6 hours.

uv run python trailblaze/rain_half_hour.py <config file> <output folder>
"""

import sys

import numpy as np

from wam2layers.config import Config
from wam2layers.tracking import simulation
from wam2layers.utils.calendar import round_cftime

original = simulation.load_data


def load_data(t, config, subset="fluxes"):
    ds = original(t, config, subset).copy()
    if subset == "fluxes":
        end_of_hour = original(
            round_cftime(t, config.input_frequency, "ceil"), config, subset
        )
        ds["precip"], ds["evap"] = end_of_hour.precip, end_of_hour.evap
    return ds


def run(shifted):
    simulation.load_data = load_data if shifted else original
    config = Config.from_yaml(sys.argv[1])
    config.output_folder = f"{sys.argv[2]}/{'shifted' if shifted else 'original'}"
    sim = simulation.Simulation(config)
    sources, tagged, per_period = 0, 0, []
    sim.write = lambda: None  # so the totals are not reset
    sim.run()
    return sim.output[[sim.totals[0], "tagged_precip"]].load()


old, new = run(False), run(True)
weight = np.cos(np.deg2rad(old.latitude))
for var in old:
    a, b = (old[var] * weight), (new[var] * weight)
    r = np.corrcoef(a.values.ravel(), b.values.ravel())[0, 1]
    moved = abs(b / b.sum() - a / a.sum()).sum() / 2
    print(
        f"{var}: total {100 * float(b.sum() / a.sum() - 1):+.2f}%, correlation {r:.5f}, share in another place {100 * float(moved):.1f}%"
    )
for coord in ["latitude", "longitude"]:
    c = [
        float((x.e_track * weight * x[coord]).sum() / (x.e_track * weight).sum())
        for x in (old, new)
    ]
    print(f"mean {coord} of the sources: {c[0]:.2f} -> {c[1]:.2f}")
