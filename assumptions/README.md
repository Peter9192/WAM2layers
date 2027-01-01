# How much do the assumptions of WAM2layers matter?

WAM2layers simplifies the atmosphere: two layers, a fixed boundary, a factor for the mixing. We changed these choices one by one. What happens to the results, and which choices should you worry about?

**In short:** the largest uncertainty is how water mixes in the vertical. That alone can move 15 to 40% of the sources to another place. The boundary between the layers is well chosen, and 22 levels of input are enough.

| | Assumption | Eifel | West Africa | What to do |
|---|---|---|---|---|
| [A](a_boundary.md) | The boundary between the layers is at about 80% of the surface pressure. *Tried: 75 to 85%* | 2% | 6% | Keep |
| [B](b_mixing.md) | The layers exchange 3 times the net flux. *Tried: 1 to 10* | 7% | 12% | Keep, but show the range: also run with 1 and 10 |
| | *Tried: no extra mixing, or complete mixing* | 17% | 26% | |
| [C](c_diffusion.md) | Simple scheme for the wind, that spreads out water. *Tried: a second-order scheme* | 5% | 9% | Good enough for most work. An option for later |
| [D](d_levels.md) | 22 levels of input. *Tried: 65 levels* | 1% | 2% | Keep |
| | *Tried: the 7 pressure levels of CMIP6* | 7% | 7% | Mention it when you use these |
| [E](e_layers.md) | Two layers. *Tried: 65 layers, mixed in three ways* | 13 to 37% | 18 to 36% | Keep, but don't trust details. Research: a better rule for the mixing |
| | *Timestep of 600 seconds. Tried: 60 seconds* | 5% | 0.2% | Use a shorter step if the model warns about the moisture flux |

*The percentages: which part of the sources of rain (Eifel), or of the rain (West Africa), ends up in another place than in the usual model. The largest value of each range. All runs use the same version of the code (`src` in [results.csv](results.csv)).*

## How to read these numbers

- **"In another place"**: we divide each map by its own total, and add up the differences between two maps. 0% means the same pattern, and 100% no overlap at all. It doesn't say how *far* the water moved: to the next cell counts as much as to another continent. So on a map it often looks less bad.
- **No run is known to be right.** A difference shows how much a choice matters, and not which one is better. Only for the blob in C do we know the answer.
- **Two cases, of a few days in July 2021.** For monthly or yearly averages, and for large regions, we expect smaller differences. We did not test this.

## The cases

- **Eifel**: where did the rain of 13 and 14 July 2021 come from? Backward, for the flood in Germany and Belgium. We go back to 1 July with 22 levels for A, C and the timestep, and to 11 July with all levels for B, D and E.
- **West Africa**: where does the water rain out that evaporated around Lake Volta on 11 July 2021? Forward, until 15 July, with all levels.

Both use hourly ERA5 on 0.25°, and only water vapour, no clouds. Unless a page says otherwise, we use the usual boundary, a mixing factor of 3 (`mixing`, `kvf` in the config file), and steps of 120 seconds.

## Did we check ourselves?

- The experiments have their own time loop (`common.py`), that calls the functions of the package. It gives the same results as the package (`check_common.py`).
- 65 layers that we mix in two groups give two layers back: at most 0.004% is in another place.
- With steps of 120 seconds instead of 60, 0.04% is in another place. So differences on these pages are not caused by the timestep. With 600 seconds, the model holds back 9% of the wind in the Eifel case.
- We found one error in the model: with very strong mixing, layers could swap their water, or create it ([#137](https://github.com/Peter9192/WAM2layers/pull/137)). These runs are from before that repair. We repeated the ones with 2, 3, 10 and 65 layers and a factor of 3. Only that with 65 layers changes: 1.2% for the Eifel, and 0.01% for West Africa. We don't use it for any conclusion.
- For each run, [results.csv](results.csv) shows how much water was found, left the domain, is still in the air, or was lost or gained. Lost and gained are below 0.1% in most runs, and at most 0.7%.

## Run it yourself

Make a folder `data-stress` next to the repository. `get_data.py` downloads 49 GB and keeps 5 GB of it. The Eifel case of 14 days uses the example data from the [quickstart](../docs/quickstart.md).

```sh
uv run --extra arco assumptions/get_data.py ../data-stress/all-levels
uv run assumptions/check_common.py
uv run assumptions/a_boundary.py eifel                     # each page shows its commands
uv run assumptions/table.py eifel boundary "usual formula" # the results, as a table
uv run --extra viz assumptions/figures.py                  # the figures
```

Data: ERA5 from the Copernicus Climate Change Service, via [ARCO-ERA5](https://github.com/google-research/arco-era5).
