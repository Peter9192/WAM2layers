# B. How much do the layers mix?

Apart from the net flux, the model moves extra water up *and* down between the layers. Our choice is 3 times the net flux in both directions: the mixing factor (`mixing`, or `kvf` in the config file). What does it do, and is 3 a good number?

## Theory

The vertical flux in the model is what closes the water balance: it is only the *net* flux. In reality, air goes up in one place and down in another, in the same grid cell. That moves tracked water, also if the net flux is 0.

[Van der Ent et al. (2014)](https://doi.org/10.5194/esd-5-471-2014) found the 3 by trial and error. With only the net flux, one layer was full of tracked water while the other was almost empty. They thought that turbulence was missing, especially when it rains. They used cells of 1.5°, and did not find their results very sensitive to it. Today we use 0.25°, and look at single events.

Note what "times the net flux" means. Where the net flux is small, there is no mixing, also in a storm. And any error in the net flux gives extra mixing as well.

## What we measured

### What the factor does

![Two graphs of the effect of the mixing factor, compared with a factor of 3, and compared with all levels](figures/mixing.png)

*Left: compared with the usual factor of 3. Right: compared with runs in which each level is a layer, see [E](e_layers.md).*

| Mixing factor | Eifel: elsewhere | found | West Africa: elsewhere | found |
|---|---|---|---|---|
| 0 | 16.5% | 27.0% | 22.4% | 22.6% |
| 1 | 7.3% | 25.2% | 11.0% | 21.6% |
| 2 | 2.8% | 24.6% | 4.3% | 21.2% |
| **3** | - | 24.3% | - | 20.9% |
| 5 | 3.3% | 24.0% | 5.3% | 20.8% |
| 10 | 7.2% | 23.8% | 11.6% | 20.9% |
| complete mixing | 15.5% | 23.4% | 25.8% | 21.5% |

- Between 2 and 5, little changes. Between 0 and 1, a lot. So it matters much that there is a mixing factor, and less which one.
- With two weeks for the Eifel instead of four days, we find the same: 16.6%, 7.1%, 2.7%, 3.2%, 6.9% and 14.9%.
- On 1.5°, the grid of Van der Ent, it matters about a third less: 11.9% for the Eifel (14 days) and 15.9% for West Africa with a factor of 0.

### Which factor is closest to a model with all levels?

That depends on how we mix that model with all levels, and we don't know how strong it should be:

| Mixing factor | no mixing | boundary layer | boundary layer and rain |
|---|---|---|---|
| 0 | 27%, 33% | 16%, 24% | 19%, 34% |
| 1 | 32%, 33% | 21%, 27% | 14%, 23% |
| 2 | 35%, 34% | 25%, 30% | 13%, 19% |
| **3** | 37%, 36% | 27%, 33% | 13%, 18% |
| 5 | 40%, 37% | 30%, 36% | 15%, 18% |
| 10 | 43%, 40% | 33%, 40% | 18%, 21% |

*Sources or rain in another place than with all levels. First the Eifel, then West Africa.*

If showers mix the whole column, a factor of 2 to 5 is best. If only the boundary layer is mixed, then it is 0, because the lower layer already is mixed in our model. So we think that the 3 mostly stands for showers, as Van der Ent et al. did. But the model applies it everywhere, also where it doesn't rain.

### Is the net flux itself right?

ERA5 also has the vertical wind. We compared both in the night and morning of 13 July, at the boundary between the layers.

- They agree: the correlation is 0.89 to 0.95, and the mean size is the same within 7%.
- Except from 9 to 10 UTC: then the correlation is 0.67 to 0.69. ERA5 starts from new observations twice a day, at 9 and 21 UTC, so the water jumps between 9 and 10, and between 21 and 22. Our balance sees this as a flux: it is 1.3 to 1.6 times as large as in the hours around it. That then gets 3 times as much mixing as well.
- In larger cells, up and down partly cancel. We can see how much exchange is lost in that way: on 1.5° it is 0.15 to 0.19 times the net flux, and on 3° 0.33 to 0.47 times. So this explains a mixing factor of about 0.2 and not of 3. Thunderstorms and turbulence are smaller than 0.25°, so they are not in this number.

## Advice

- Keep the 3: we found no better number, and between 2 and 5 little changes.
- Give the range: do your run again with a factor of 1 and 10. For single events, that says more than any other test in this study that you can do with a setting.
- Don't look for a better number, but for a better rule: more mixing where it rains or where the boundary layer is deep, for example. The factor now also gives extra mixing where the input has an error, such as at 10 and 22 UTC.

## What this doesn't show

- We don't know the right amount of mixing. That needs the fluxes of convection and turbulence from the weather model itself. As far as we know, ERA5 has these in its archive (MARS), but we did not look at them.
- The comparison of the fluxes is for ten hours.

## How we did it

11 to 15 July 2021, all levels, hourly ERA5 on 0.25°, steps of 120 seconds. The usual boundary between the layers. "Complete mixing" mixes both layers after each step; it is not a high factor, because that had an error in the code ([#137](https://github.com/Peter9192/WAM2layers/pull/137)).

```sh
uv run assumptions/b_mixing.py eifel-short           # or africa, or eifel for two weeks
uv run assumptions/b_mixing.py eifel-short 1.5       # on 1.5°
uv run assumptions/b_vertical_flux.py eifel-short
```
