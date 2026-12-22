---
file_format: mystnb
kernelspec:
  name: python3
---

# Step by step

What does WAM2layers do when you type `wam2layers track`? On this page we run a small
simulation ourselves, one timestep at a time. You can copy the code to a notebook and
change it. The results on this page are calculated when the documentation is built.

We use an example that is included in the source code: rain in the Rhine basin on 31
August 2022. We track it backward, to see where it evaporated.

```{code-cell} python
:tags: [remove-cell]
import logging
import os
import warnings

os.chdir("../..")  # the paths in the example start at the base of the repository
logging.disable()
warnings.filterwarnings("ignore")
```

```{code-cell} python
from wam2layers.analyse.visualization import plot_map
from wam2layers.config import Config
from wam2layers.forcing.store import open_store
from wam2layers.output import write_output
from wam2layers.track.simulation import Simulation

config = Config.from_yaml("tests/test_data/config_rhine.yaml")
forcing_data = open_store("tests/test_data/verify_output/preprocessed_data", config)
sim = Simulation(forcing_data, config)
sim.time
```

The simulation is driven by forcing data: the moisture and the fluxes in each layer,
rain and evaporation. Here it comes from a store that was made before, but it can come
from anywhere that gives a dataset for a time: `forcing_data(time)`. The page on
[forcing data](forcing.md) makes it from the raw data, step by step.

Tracking backward starts at the end. Nothing has been tagged yet. Take a single step:

```{code-cell} python
sim.step()
print(sim.time)
plot_map(sim.output.s_track_restart.sum("layer"), sim.tagging_region);
```

Rain in the region is now tagged, and added to the tracked moisture in the atmosphere. In
each step, the model

1. loads the total moisture before and after the step, and the fluxes in between;
2. limits the fluxes, so that a grid cell can't lose more water than it has;
3. calculates how much moisture is exchanged between the layers;
4. moves the tracked moisture along with all these fluxes, adds newly tagged moisture, and
   removes what leaves the atmosphere.

After a few more hours, the tracked moisture has moved against the wind:

```{code-cell} python
for _ in range(60):  # 10 hours
    sim.step()
print(sim.time)
plot_map(sim.output.s_track_restart.sum("layer"), sim.tagging_region);
```

Some of it has already reached the place where it evaporated. This is the result that we
are usually interested in:

```{code-cell} python
plot_map(sim.output.e_track, sim.tagging_region);
```

To continue until the end, loop over `sim.run()`. It gives the output at each output
time, for example to write it to files, as the [command line](using.md) does:

```python
for time, output in sim.run():
    write_output(output, time, config)
```

The simulation never changes its state in place. To go back to an earlier moment, keep
`saved = sim.time, sim.state`, and later set `sim.time, sim.state = saved`.
