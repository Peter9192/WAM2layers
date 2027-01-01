# E. What do we lose with two layers?

What if the model had three layers, or a layer for each of the levels of ERA5? Then we don't need an average wind for each layer any more.

## Theory

Making two layers does two things at once:

1. **One wind per layer.** In reality, water at the bottom of a layer moves in another direction than water at the top.
2. **Each layer is completely mixed.** Water that evaporates is in the whole lower layer straight away, up to 2 km.

With a layer for each level, both are gone. But that is not simply better: in the atmosphere, turbulence and showers *do* mix the air. Two layers have a lot of mixing built in. With many layers, we have to say ourselves what gets mixed. We don't know that, so we tried three ways, from too little to probably too much:

- **no mixing**: only the net vertical flux;
- **boundary layer**: everything below the boundary layer top of ERA5 is completely mixed;
- **boundary layer and rain**: and also the whole column, wherever it rains more than 0.1 mm per hour.

None of these is the truth. Together, they show the range.

## What we measured

![Two graphs: the difference between 2, 3, 5 and 10 layers and a model with all levels](figures/layers.png)

*Which part of the sources (Eifel) or of the rain (West Africa) is in another place than with 65 layers, one for each level. The colours are the three ways to mix those 65 layers.*

| In another place than | Eifel: two layers | West Africa: two layers |
|---|---|---|
| all levels, no mixing | 37% | 36% |
| all levels, boundary layer mixed | 27% | 33% |
| all levels, boundary layer and rain mixed | 13% | 18% |

*Two layers: as usual, with a mixing factor of 3.*

![Four maps of the rain from Lake Volta, with two layers and with all levels](figures/layers_map.png)

*Where the water rains out that evaporated around Lake Volta on 11 July 2021.*

- **How we mix matters more than how many layers we have.** The three versions with all levels differ 14 to 37% from each other for the Eifel, and 21 to 44% for West Africa. Two layers with a factor of 3 are not further off than that.
- The usual model is closest to the version in which rain mixes the whole column. So it is a model with strong mixing.
- How much we find also depends on it: 24% of the rain in the Eifel within four days with two layers, and 27 to 35% with all levels. In West Africa 21%, and 18 to 21%.
- **More layers with the same factor of 3 is not a step in one direction.** Then there is less mixing, because water has to go through more boundaries. Three layers without extra mixing are close to all levels with a mixed boundary layer: 8% and 9%.
- 22 levels instead of 65, each as a layer and without mixing, gives a difference of 3% and 2%.

### Is it the wind or the mixing?

We can also take away only one of the two simplifications. Without extra mixing:

| Compared with two layers | Eifel | West Africa |
|---|---|---|
| all winds, but the water in each layer is mixed | 1.0% | 3.8% |
| one wind per layer, but the water isn't mixed | 15% | 17% |
| both: all levels | 27% | 33% |

So the average wind itself hardly matters. That is logical: if the water in a layer is mixed, its transport *is* that of the average wind. (The small difference that is left is from winds in opposite directions in one layer. The average hides those.) What matters is that we mix each layer. Only if the tracked water can stay at its own height, it matters that the wind is different there.

## Did we make a mistake with so many layers?

- If we give all levels above the boundary the same wind, and those below it too, and mix both groups after each step, we should get the model with two layers back. We do: the difference is at most 0.004%.
- Thin layers can lose more water in a step than they have. The model had to hold back at most 0.1% of the wind and 0.2% of the exchange between layers (1.9% with a factor of 3). At most 0.7% of the tracked water got lost.
- With steps of 60 seconds instead of 120, at most 0.08% is in another place.

## Advice

- Keep two layers as the default, but don't see the result as more exact than about 15 to 35% of the sources in another place. That is for single events of a few days.
- If you want to improve the model, start with *what mixes the water*, and not with more layers. A next step could be three layers, and mixing that follows from the boundary layer and the rain in the input, instead of from the net flux. That needs more research first.
- The core of the model can work with any number of layers now ([#117](https://github.com/Peter9192/WAM2layers/pull/117)), so others can try this.

## What this doesn't show

- No run is known to be right. That needs a model that follows water inside the weather model itself, or measurements such as isotopes.
- Our extra mixing with rain is a rough guess: light rain from a thin cloud doesn't mix the whole column.
- In all runs, rain comes from all layers in proportion to their water. With many layers, that is a choice as well. We did not test it.
- Four days in July, two places. Over a longer period, errors may partly cancel, or add up.

## How we did it

11 to 15 July 2021, ERA5 levels 73 to 137, hourly on 0.25°, steps of 120 seconds. The boundaries for 3, 5 and 10 layers divide the water of the case equally. For 3 layers these are at 0.90 and 0.75 times the surface pressure for the Eifel, and at 0.91 and 0.77 for West Africa.

```sh
uv run assumptions/e_layers.py eifel-short few      # or africa
uv run assumptions/e_layers.py eifel-short levels   # about 15 minutes per version, 1.5 GB of memory
uv run assumptions/e_layers.py eifel-short why
uv run assumptions/e_layers.py eifel-short check
```
