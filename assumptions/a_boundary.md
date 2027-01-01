# A. Where should the boundary between the two layers be?

WAM2layers divides the air in two layers, at about 80% of the surface pressure: 0.73 times the surface pressure, plus 74 hPa. That is about 813 hPa above the sea, or 2 km up. What if it was somewhere else?

## Theory

Where does this number come from? [Van der Ent et al. (2014)](https://doi.org/10.5194/esd-5-471-2014) found it by trial and error: it "appeared to best capture the division between sheared wind systems". In other words, the wind should be different *between* the layers, and the same *within* a layer. That is because the model only knows one wind for each layer.

We can calculate this. In each column, the wind differs from height to height. We take all those differences (their variance, weighted with the water), and see which part is left if each layer only has its average wind. The best boundary keeps most.

## What we measured

![Two graphs: the effect of the boundary on the results, and the part of the wind differences that two layers keep](figures/boundary.png)

Left: which part of the sources (Eifel) or of the rain (West Africa) ends up in another place than with the usual boundary. Right: the part of the wind differences that the two layers keep.

| Boundary | Eifel: elsewhere | found | West Africa: elsewhere | found |
|---|---|---|---|---|
| 0.65 × surface pressure | 6.6% | 41.3% | 12.7% | 22.2% |
| 0.75 | 2.1% | 42.0% | 5.6% | 21.5% |
| **usual formula** | - | 42.2% | - | 20.9% |
| 0.80 | 0.2% | 42.2% | 0.5% | 21.0% |
| ERA5 level 111, as in INSPIRE | 0.4% | 42.2% | 0.1% | 21.0% |
| 0.85 | 1.7% | 42.2% | 6.5% | 20.4% |
| 0.95 | 7.8% | 42.1% | 24.0% | 22.1% |
| half of the water in each layer | 1.8% | 42.1% | 3.0% | 20.5% |

- In both cases, the usual boundary is the best of those that we tried: it keeps 55% of the wind differences for the Eifel, and 63% for West Africa.
- Around it, the graph is flat. Between 0.75 and 0.85, two layers keep at least 50% and 57%.
- The boundary matters more in West Africa. There, the monsoon comes in from the southwest below dry wind from the east: for 48% of the water, the wind in the two layers differs by more than 90°. For the Eifel that is 11%.
- How much water we find hardly depends on it. *Where* we find it does.

## Advice

Keep the formula. We can now give a better reason for it than trial and error. Level 111 and 0.80 times the surface pressure give the same results.

## What this doesn't show

- Two cases in July. In winter or above mountains, the best boundary may be elsewhere. `a_shear.py` calculates the graph on the right without any tracking, so that is a quick check for your own case.
- Even the best boundary loses almost half of the wind differences. What that does to the results is in [E](e_layers.md).

## How we did it

Eifel: 1 to 15 July 2021, 22 levels, rain of 13 and 14 July, backward. West Africa: 11 to 15 July 2021, all levels, evaporation around Lake Volta on 11 July, forward. Both with a mixing factor of 3, steps of 120 seconds and the input that [the first page](README.md) describes.

```sh
uv run assumptions/a_boundary.py eifel    # or africa
uv run assumptions/a_shear.py eifel
```
