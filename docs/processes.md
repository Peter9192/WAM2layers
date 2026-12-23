---
file_format: mystnb
kernelspec:
  name: python3
---

# What happens to the water

The model first works out where *all* water goes in a time step, and then follows the
tagged part of it. Eight processes move water. This table comes from the code itself, so it can't
be out of date:

```{code-cell} python3
:tags: [remove-input]

from IPython.display import Markdown

import wam2layers as wam

rows = [f"| {name} | `{equation.replace('|', chr(92) + '|')}` | {words} |"
        for name, (equation, words) in wam.PROCESSES.items()]
Markdown("\n".join(["| Process | kg per step | In words |", "|---|---|---|", *rows]))
```

See them move: <a href="_static/story.html">follow the rain back</a> is one page with films of real rain, in which you can
stop inside a step, tap on a box and read its bookkeeping. It works without internet.

## A case to check on paper

Nine boxes in a row hold 8 kg/m² of water each. The wind carries a quarter of each box to the next one in an hour.
Tag all water in the third box, and follow it for two hours:

```{code-cell} python3
import numpy as np

quarter = 111194.93 / 3600 / 4  # m/s, for boxes of one degree on the equator
air = wam.made_up(hours=2, longitude=np.arange(9.0), water=8, east=quarter)
third = air.water.isel(time=0) * (air.longitude == 2)
wam.track(air, air=third, longest_step=3600).in_air.values.round(3).ravel()
```

The first hour, 8 becomes 6 and 2. In the second hour, a quarter of each moves on: 4.5, 3 and 0.5. The middle of the tagged water
moves as fast as the wind, but it also spreads out. That is a side effect of mixing each box in every step.

## Water that vanishes

The weather data don't add up. Sometimes a box has less water than wind, rain and evaporation can explain, and an hour later more.

**When the data lose water without saying why, we leave its tag behind on the rest. That is right if the loss is an error that comes back later,
and wrong if the water really left.** Water that appears without a reason has no tag.

The data can't say which of the two it is. We chose this rule because the hourly errors of ERA5 mostly cancel: for the flood of the Eifel in
July 2021, 16% of the rain stays without an explanation, and 72% if the tag would leave too. The output has `appeared` and `vanished`,
so you can always see how much the rule matters.
