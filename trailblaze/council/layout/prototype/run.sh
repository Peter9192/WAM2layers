#!/bin/bash
# prototype/run.sh <name>: run a script of the council against the prototype, in the root of base, without writing files there
cd ~/wam2layers/council/base; P=.venv/bin/python; [ "$1" = performance ] && P=~/wam2layers/expedition2/linear-jax/.venv/bin/python
MPLBACKEND=Agg PYTHONPATH=$HOME/wam2layers/council/designs/final/prototype $P - <<PY
import runpy, sys, types, time
import wam2layers, matplotlib.pyplot as p, matplotlib.figure as f, xarray
p.savefig = f.Figure.savefig = lambda *a, **k: None
xarray.Dataset.to_netcdf = lambda *a, **k: None
w = types.ModuleType("wam2layers.wings"); sys.modules[w.__name__] = w; wam2layers.wings = w
try:
    import fast; w.fast = fast; sys.modules["wam2layers.wings.fast"] = fast
except ImportError: pass
t = time.time(); runpy.run_path("../designs/final/$1.py", run_name="__main__"); print("$1 ran in", round(time.time() - t, 1), "s")
PY
