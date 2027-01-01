# C. What does numerical diffusion do?

In the model, tracked water spreads out faster than in the real atmosphere. This is called numerical diffusion. Would another way of calculating change the results, or smaller grid cells?

## Theory

All water in a grid cell counts as mixed. So as soon as some tracked water enters a cell, a part of it can leave on the other side in the next step. [This page](../docs/numerical_diffusion.md) explains it, with a movie. Each step adds $|u| \Delta x \Delta t (1 - C)$ to the variance in the x direction, and the same with $v$ in the y direction. $C$ is the part of the water that leaves a cell in one step.

- It always adds up: also if the wind turns, or if you track back again. So for a wind that blows along the grid, the spread is about $\sqrt{\text{distance} \times \text{cell size}}$, if the steps are short. After 1000 km on 0.25° that is 170 km, and on 1.5° 410 km.
- Written as real turbulence, it is a diffusivity of $|u| \Delta x (1 - C) / 2$: about 1 × 10⁵ m²/s for 10 m/s on 0.25°. For comparison: the particle model FLEXPART uses 50 m²/s for turbulence above the boundary layer ([Stohl et al., 2005](https://doi.org/10.5194/acp-5-2461-2005), section 4.4). It adds larger eddies, that the wind data don't show, in another way. So not all of our spread is wrong, but it follows from the grid and not from the weather.

There are two ways to get less of it:

- **Smaller cells**, here with the same wind and water. Half the cell size gives half the diffusivity, and costs 8 times as much.
- **A second-order scheme**: this looks at the neighbours, to see on which side of the cell the tracked water is.

## What we measured

First a case where we know the answer. A blob moves in a wind of 10 m/s, that turns around once in four days. So it should come back as it was.

![A blob after four days: with the usual scheme, a second-order scheme and smaller cells](figures/blob.png)

*Orange: where there is half of the highest value.*

| | Extra spread | Highest value left | In another place |
|---|---|---|---|
| Usual scheme | 225 km (theory: 225 km) | 0.12 | 66% |
| Usual scheme, cells in 2 × 2 | 159 km | 0.22 | 52% |
| Usual scheme, cells in 4 × 4 | 113 km | 0.35 | 37% |
| Second-order scheme | 36 km | 0.63 | 12% |

So for a small blob the error is large. But in a real case, we add up the sources of many hours:

| In another place than with the usual scheme | Eifel | West Africa |
|---|---|---|
| Usual scheme, cells in 2 × 2 | 2.2% | 4.3% |
| Usual scheme, cells in 4 × 4 | not done | 7.2% |
| Second-order scheme | 4.8% | 9.0% |
| Second-order scheme, cells in 2 × 2 | 5.1% | 10.5% |
| Second-order scheme, cells in 4 × 4 | not done | 11.0% |

- **Both ways go to the same answer.** In West Africa, the usual scheme is 11% off from the last run in this table. With cells in 2 × 2 that is 6.9%, and with 4 × 4 it is 4.1%. The second-order scheme is already within 2.7% without smaller cells, and within 0.8% with 2 × 2. For the Eifel it is the same: 5.1% off with the usual scheme, and 0.7% with the second-order scheme (compared with that in 2 × 2).
- The sources get a bit more compact. The area with half of them becomes 8% smaller for the Eifel, and for West Africa 16%. We find a bit more: 42.5% instead of 42.2%, and 22.4% instead of 20.9%.
- It matters more in West Africa, because there we follow water from a small area.

### Does this explain INSPIRE?

[INSPIRE](https://doi.org/10.1175/BAMS-D-25-0057.1) compared moisture tracking models for three cases of extreme rain. In the published results, WAM2layers has more spread-out sources than most: the smallest area with half of the sources is

| 1000 km² | Pakistan | Australia | Scotland |
|---|---|---|---|
| WAM2layers | 8800 | 5600 | 6200 |
| UTrack (5 runs) | 7100 to 7300 | 5000 to 5100 | 5000 to 5900 |
| versions of FLEXPART and LAGRANTO | 1800 to 5800 | 2200 to 4300 | 1500 to 7000 |
| WRF-WVT, that makes its own weather | 18600 | 35100 | 19500 |

We repeated the first three days of the tracking in each case with the second-order scheme. Then our area becomes 13%, 4% and 27% smaller. That is about as large as the difference with UTrack, but much smaller than that with most other models. So numerical diffusion explains a part of it. We only did three days, so we can't say how much it is for the whole period. All numbers are in `inspire_spread.csv`.

## Advice

- Keep the usual scheme: it is simple, and in our cases the difference is 5 to 10%. That is less than the effect of the mixing (see [B](b_mixing.md) and [E](e_layers.md)).
- If you follow water from a small area, or want to compare with a particle model, a second-order scheme helps more than smaller cells, and costs much less. In `c_diffusion.py` it is 30 lines. It can lose some tracked water where the input doesn't close: 0.3% here.
- Less diffusion is not always more realistic, because the real atmosphere also spreads water.

## What this doesn't show

- Smaller cells here have the same wind as the large ones. Real data on a finer grid also have smaller eddies and showers.
- We did not compare with the real spread of a plume in the atmosphere.

## How we did it

Eifel: 1 to 15 July 2021, backward. West Africa: 11 to 15 July 2021, forward. Steps of 120 seconds, and shorter for smaller cells: 60 seconds for 2 × 2, 30 for 4 × 4.

```sh
uv run assumptions/c_diffusion.py blob
uv run assumptions/c_diffusion.py eifel     # or africa
uv run assumptions/c_diffusion.py africa 4  # cells in 4 x 4
uv run assumptions/c_inspire.py ours        # needs the input of INSPIRE
```
