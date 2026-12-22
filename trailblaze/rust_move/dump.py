"""Save the arguments of core.move during a global step, and time numpy.

uv run python trailblaze/rust_move/dump.py <folder with config.yaml>
cd trailblaze/rust_move && cargo run --release -- data
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

from wam2layers import model as core
from wam2layers.config import Config
from wam2layers.track import simulation

D = os.path.dirname(os.path.abspath(__file__)) + "/data"
captured = {}
original = core.move


def capture(*args):
    captured["args"] = args
    return original(*args)


core.move = capture
os.chdir(sys.argv[1])
c = Config.from_yaml("config.yaml")
c.output_folder = "out_rust"
sim = simulation.Simulation(c)
for _ in range(30):  # so that some moisture is tracked
    sim.step()
s_track, s_start, s_end, fx, fy, fz, source, sink, grid, dt, kvf = captured["args"]
arrays = dict(
    s_track=s_track,
    s_start=s_start,
    s_end=s_end,
    fx=fx,
    fy=fy,
    fz=fz,
    source=np.broadcast_to(source, s_start.shape),
    sink=sink,
    area=grid.area[:, 0],
)
for name, a in arrays.items():
    np.ascontiguousarray(a, dtype="f8").tofile(f"{D}/{name}.bin")
M, N = s_start.shape[1:]
Path(f"{D}/meta.txt").write_text(f"{M} {N} {dt} {kvf}\n")
args = captured["args"]
start = time.perf_counter()
for _ in range(20):
    result = original(*args)
print(
    f"numpy move: {(time.perf_counter() - start) / 20 * 1000:.1f} ms per step, grid {M} x {N}, periodic {grid.periodic}"
)
for name, a in zip(["s_track", "tracked", "losses", "gains"], result):
    np.ascontiguousarray(a, dtype="f8").tofile(f"{D}/expected_{name}.bin")
