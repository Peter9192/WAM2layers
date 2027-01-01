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

@@TABLE@@

## Advice
@@ADVICE@@
