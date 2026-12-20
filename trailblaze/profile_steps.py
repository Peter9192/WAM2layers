"""Where does the time go? uv run python trailblaze/profile_steps.py <config file>"""

import cProfile
import pstats
import sys

from wam2layers.config import Config
from wam2layers.tracking.simulation import Simulation

sim = Simulation(Config.from_yaml(sys.argv[1]))
sim.step()  # includes opening the files
with cProfile.Profile() as profile:
    for _ in range(4):
        sim.step()
pstats.Stats(profile).sort_stats("cumulative").print_stats("wam2layers|getitem|sel")
