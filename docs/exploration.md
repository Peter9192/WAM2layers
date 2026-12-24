# What we learned from exploring

```{note}
Claude, an AI agent, wrote this page and did almost all of the work that it describes. Peter Kalverla reviewed the page.
```

In December 2026 we took WAM2layers apart, to find out where it could go. We rebuilt the
model in many ways, some of them extreme, and compared each version with the current one.
This page tells what we tried, what we learned from it, and what we still don't know.

Nothing here has been decided for WAM2layers. It is an exploration in one fork
([Peter9192/WAM2layers](https://github.com/Peter9192/WAM2layers)), and an invitation to
discuss it.

```{admonition} In short
- **The code follows its numerical scheme**, apart from a list of bugs. Rebuilt versions give nearly
  the same results.
- **How we treat the vertical is the largest uncertainty we tested**: the mixing between the layers (`kvf`),
  and the number of layers. It matters more than the numerical scheme, as long as the time step is short enough.
- **Backward tracking finds more than forward tracking.** The two directions treat water that
  appears without a cause differently. Such water comes from ERA5, and from our own limit on the wind.
- **Tracking can be 3 to 9 times faster** in plain numpy, with much less code.
- **None of this shows that the answers are right.** For that, we need to compare with a model that tags its
  own water.
```

## How we worked

Almost all of the work was done by AI agents (Claude), with Peter Kalverla asking the
questions and drawing the conclusions. There were three rounds:

1. **Guided exploration.** Peter gave directions, one agent worked on them, and Peter reviewed. This was ad hoc: we tested ideas
   as they came to mind. The agent repaired bugs, made the model work with any number of layers instead of two, added other
   numerical schemes, and changed the structure of the code.
2. **Nine explorers.** Each started from the original code and took one question to its
   extreme. What is the simplest code that does the same? How wrong are we? What if the data
   is the bottleneck? Which API do users want? And the same for Rust, JAX, graphics cards,
   coupling with other models, and separate packages.
3. **A council.** Nine characters, such as a purist, a sceptic and a maintainer, made three competing
   designs. A neutral architect combined them into one design proposal, and wrote down who disagreed. Then each character built
   something on top of it. Below, we call the result "the council's design".

Please keep three things in mind when reading the results:

- All agents are copies of the same AI, and they read parts of each other's work. When they
  agree, that is weak evidence. We rely on measurements.
- Most numbers come from **one case**: the rain in and around the Eifel on 13 and 14 July
  2021, tracked back over two weeks, with ERA5 at 0.25° and usually steps of 480 seconds.
  Other cases can give other numbers.
- "Misplaced" is the part of the source that you would have to move to turn one map into the
  other. It measures a difference between two versions, not always an error.

## What we learned about the code

- **There is still a lot of room for performance improvement.** Tracking the Eifel case takes 71
  seconds now, and 8 to 18 seconds in the fastest numpy versions. The main cause is xarray inside the time loop, not
  Python itself. Preprocessing (48 seconds) comes on top, and can be about twice as fast. Some of the faster versions use more memory.
- **One step can serve both directions.** Backward is forward with the time reversed, and with rain and evaporation
  swapped, once unexplained water is treated alike.
- **The model can be much smaller.** The simplest version has 600 lines of code for preprocessing and tracking, where the same parts now have
  almost 3000, and needs 5 packages instead of 19. But it can do less.
- **Our tests missed things.** You could remove the limit on the vertical flux and all tests would
  still pass. ERA5 rarely reaches that limit, so we need made-up extreme weather to test it.

### Ideas we explored

These are strengths and weaknesses, not decisions. The times are for tracking the Eifel case, unless it says otherwise.

| Idea | Strengths | Weaknesses |
|---|---|---|
| **The simplest code that does the same**: one file for the model, one script per dataset | easy to read from top to bottom; 18 s | no config file or command line; users write a short Python script |
| **Python functions around xarray**, designed from three imaginary users and their notebooks | mistakes show up at once; each result remembers its settings; 8 s | old config files stop working; no real user was asked |
| **Any number of layers** instead of two | the core hardly gets more complicated, and two layers give the same results; shows how much the two-layer assumption matters | ten layers take 7 minutes instead of half a minute; thin, dry layers need many small steps |
| **More accurate numerical schemes** (flux limiters, MPDATA, third order) | less smearing | harder to read; the fast ones need compiled code; with most of them the two directions no longer match exactly |
| **Splitting the time step** where the wind is strong | no need to slow down the wind; any time step works | grids and weather determine the computing time; near the poles it needs an exception |
| **Following parcels** instead of using a grid | an independent check of the numerics, without smearing | a second model to maintain; needs many parcels, so it isn't faster |
| **Compiled Python (numba) for decades of global data** | 6 s; many regions in one run; continues after a crash | an extra dependency and more code; downloading 40 years takes about a month |
| **JAX** | 6 s; derivatives, so how the result responds to each input; hundreds of regions at once on a graphics card | 1 to 5 GB of packages; another way of thinking |
| **Rust** | the fastest on a normal processor (2 s); one engine for Python, the command line and a web page without a server | a second language to maintain |
| **Graphics card**, with a live globe in the browser | a complete run in seconds after each click | a second version of the numerics, in another language |
| **A standard model interface (BMI)** | coupling with other models really works, for example to let rain evaporate again | 41 functions that most users don't need |
| **Five separate packages** | shows which parts are useful to others: the tracking step, and perhaps the code that appends to netCDF files | five packages to maintain |
| **Every cell its own tag**, stored as a table | one table answers the question for every region, in both directions, in 30 milliseconds | one period and one set of assumptions per table; grows with the square of the number of cells |
| **Correcting the winds until the water balance closes** | less water is unexplained; forward and backward agree | it invents wind, and can hide errors in the data |
| **A library that records every run** | every figure can be repeated, and tells what has changed since | over 1000 lines of code |

![A globe with the sources of the rain, and a panel with the water balance](_static/exploration/live_globe.jpg)

*The live globe. It runs the model on the graphics card after each click. The wind and rain that you see are decoration; the numbers are real.*

![Two maps next to each other: where the rain in a box came from, and where its evaporation went](_static/exploration/every_pixel.png)

*Every cell its own tag: click on a region to see where its rain came from, and where its evaporation went.*

### The council's design

This is a proposal by the council, not a decision by us. These were its main choices:

- **First work out how all water moves, then let the tag follow.** For each time step, the model calculates how many kilograms go from each
  cell to its neighbours, to the other layer and to the ground. All physics is in that part. Following the tag is then simple, and the same in both directions.
  All three competing designs arrived at this idea.
- **Three plain xarray datasets**: the atmosphere on the levels of the source, the same data in our layers, and the output. There are no special classes for them.
- **An experiment is a short Python script.** There is no config file and no command line.
- **Only numpy in the core**, but a faster engine can replace the whole step.
- **Water that the data can't explain gets no tag**, in either direction, and is reported in the output. This was the most disputed choice. See
  *Forward and backward don't agree* below for the reason.
- **An exam comes with the model**: cases with known answers, and a list of deliberate mistakes that these cases must notice.
- **A small core with wings.** The core has 1785 lines, and only holds what every user needs. Everything else is a *wing*: it uses
  the core, but the core doesn't know about it.

The council tried out this last idea with nine wings: a film that explains every step, rain golf, clicking on a region, parcels as a second method, a range around
each answer, repeatable figures, more data sources, a very short second version of the model, and tools for maintenance. It worked: all nine ran on the same core.
But together they were three times as large as the core, and nobody owned them.

So Peter's feedback was to keep the wings out of the package. A wing then becomes a page in the documentation that
explains one idea, imports the core, and says that it isn't supported.

![A map of Europe with a cloud of tagged water and a target region](_static/exploration/rain_golf.png)

*Rain golf, one of the wings: pour water in the air, and try to make it rain in the yellow box.*

### Bugs we found

| Bug | Effect | Repair |
|---|---|---|
| Rain and evaporation were missing in the vertical flux | 1.9% too little evaporation found in the Eifel case | [#542](https://github.com/WAM2layers/WAM2layers/pull/542), merged |
| Restarting stopped with an error | no restart possible | [#544](https://github.com/WAM2layers/WAM2layers/pull/544) |
| The figure of the output left out the last period | incomplete figure | [#545](https://github.com/WAM2layers/WAM2layers/pull/545) |
| The vertical flux didn't join east and west on a global grid | small errors near the edge | [#546](https://github.com/WAM2layers/WAM2layers/pull/546) |
| A cell without any wind gave invalid numbers, which spread | most of the output lost | [#547](https://github.com/WAM2layers/WAM2layers/pull/547) |
| **Data from south to north, such as CMIP, moved in the wrong north-south direction**, without an error. Confirmed with real files | 43% of the tracked rain in the wrong place, in a test of three days | [fork #66](https://github.com/Peter9192/WAM2layers/pull/66) |
| Dew was subtracted from rain instead of added, for CMIP | 1.5% too little rain | [fork #67](https://github.com/Peter9192/WAM2layers/pull/67) |
| The height of a cell was calculated from its width | wrong areas if cells aren't square: 50% too large for HadGEM3 | [fork #68](https://github.com/Peter9192/WAM2layers/pull/68) |
| One time step outside the tagging period was tagged too | 4 to 5% too much in two short tests | [fork #69](https://github.com/Peter9192/WAM2layers/pull/69) |
| The surface pressure lost its decimals, for ERA5 on pressure levels | at most 0.6% in a cell | [fork #70](https://github.com/Peter9192/WAM2layers/pull/70) |
| Combining two named regions gave a mask of 0.5 | half of the water tagged | [fork #71](https://github.com/Peter9192/WAM2layers/pull/71) |
| Water gained by the model had the wrong sign in the log | total above 100% | [fork #72](https://github.com/Peter9192/WAM2layers/pull/72) |
| `visualize input` always stopped with an error | no figure | [fork #73](https://github.com/Peter9192/WAM2layers/pull/73) |
| `~` didn't work in paths | a folder with the name `~` | [fork #74](https://github.com/Peter9192/WAM2layers/pull/74) |
| If a download failed, the error page was saved as data | confusing errors later | [fork #75](https://github.com/Peter9192/WAM2layers/pull/75) |
| Rain and evaporation were used half an input interval late | 0.6% misplaced with hourly data; 6% of the rain missing with 6-hourly data | [fork #78](https://github.com/Peter9192/WAM2layers/pull/78) |
| `levels` in the config was ignored for CMIP | all levels were used | [fork #77](https://github.com/Peter9192/WAM2layers/pull/77) |
| The time bounds in the output were wrong if a period is incomplete | only the description | [fork #79](https://github.com/Peter9192/WAM2layers/pull/79) |
| After a restart, the percentages in the log were wrong | only the log | [fork #80](https://github.com/Peter9192/WAM2layers/pull/80) |

## What we learned about the science

### Sensitivity tests

**The vertical matters most.** The model calculates the net flux between the two layers from the water balance. On top of that it
adds mixing in both directions: `kvf` times the size of the net flux. So where there is no net flux there is no
mixing, and errors in the water balance turn into mixing. We use a `kvf` of 3. That
value was found by trial and error, on cells of 1.5 degrees
([Van der Ent et al., 2014](https://doi.org/10.5194/esd-5-471-2014)).

To test the other large assumption, we extended the model from two layers to any number. We did this twice, in separate versions of the code.
We also changed the time step, the numerical scheme and the input:

| Change, for the Eifel case | Misplaced |
|---|---|
| Time step of 240 s instead of 480 s | 2% |
| Time step of 600, 900 or 1200 s instead of 480 s | 4, 16 or 26% |
| `kvf` of 0, 1 or 10 instead of 3 | 20, 9 or 9% |
| 8 layers instead of 2, with four kinds of mixing | 17 to 30% |
| 3, 5 or 10 layers instead of 2, in the other version | 3, 10 or 16% |
| Input every 6 hours instead of every hour | 5% |
| Less smearing by the numerical scheme | 5% |
| No wind limit (see below) | 2% |

The time step has such a large effect because of the wind limit: with a long step, more of the wind is held back. Without that effect, 480 s is only
0.3% away from 60 s. This is a warning for users: with 1200 s the model finds 57% of the
rain instead of 43%, and only gives a warning. At 0.25°, use 480 seconds or less. (We measured these two rows with the repaired vertical flux.
Before that repair, the model found 42% with 480 s. That is the number we use on the rest of this page.)

We also varied six assumptions in the council's design, up to physical extremes such as no mixing and complete mixing. The
part of the rain that can be traced to evaporation on the map is 37% with our usual values, and 34 to 53% with the others.
This is not a probability range. Our usual `kvf` gives nearly the lowest number of all.
(The current model gives 42%, because it has another rule for unexplained water.)

![Map of the sources of the rain, and the range of the results](_static/exploration/eiffel_range.png)

*Main sources are the fewest cells that together hold 80% of what is found. Dark blue: in all 9 runs on the map;
hatched: only in some. Below: the range of the results over 19 runs, and how much each assumption matters. The upper end
of "found" is probably too low, because we could only include up to 4 layers.*

We also looked for a physical reason for `kvf`. If we derive the exchange from the vertical wind in ERA5, we get
about 0.26 instead of 3. That is probably too low, because showers and turbulence are smaller than a grid
cell. So we don't know the right value.

### Forward and backward don't agree

Rain in B that evaporated in A should be the same amount, whether you track forward from A or
backward from B. We checked this for all pairs of grid cells, with all rain and evaporation on the map of the Eifel case during two
weeks. Backward tracking finds 8.9% more. Nearby it hardly matters (1% within 100 km), but at 2000 to 4000 km it is 23%.

![Maps of the difference between backward and forward tracking](_static/exploration/forward_backward.png)

*How much more backward tracking finds than forward tracking, for each place where water
evaporated (left) and where it rained out (right). With the current wind limit of 1/2.*

The reason is **water that appears without a cause.** Suppose a cell holds 10 mm, and an hour later
12 mm, while wind, rain and evaporation explain only 1 mm. Then 1 mm has appeared.

- *Forward*, the model gives this water no tag. That makes sense: we don't know its origin.
- *Backward*, the model treats it as if it had been there all along. So its share
  goes to evaporation elsewhere, and more so the farther the water travels.

When both directions follow the same rule, the difference disappears: in a test on a grid of 1° it went from
5.7% to 0.003%.

The water itself has two sources. The balance of **ERA5** doesn't close, which is normal for a reanalysis, because it is
corrected towards observations. And **our own wind limit** holds back water that should have moved. With a limit of
0.8 instead of 1/2, the 8.9% becomes 5.3%.

With the new rule, the unexplained part is visible: 16% of the rain in the Eifel case. This is what
remains after water that appears and water that vanishes largely cancel. It is a choice in the
accounting, not physics. It works well for random errors, but if the data are wrong in the same direction all the time, the model
can even find more than 100% of the rain. So this term should be visible.

### The wind limit has room to loosen

To stay stable, the model limits the wind transport in each cell to half of the water in that
cell per time step. This is a deliberate safety margin, and there is a reason for it: wind that blows out of a cell on all sides
can take twice the limit. If the wind is stronger, it is slowed down. At 0.25° and 480 seconds this happens in 8% of the cells.

Our tests suggest that there is some room. This table shows how much is misplaced compared with a short step:

| Time step | Limit 1/2 (now) | 0.8 | 1 |
|---|---|---|---|
| 480 s | 2.3% | 0.2% | 0.2% |
| 600 s | 5.8% | 0.6% | 0.3% |
| 900 s | 16% | 4.6% | 16%, and a lot of water is created |

*Compared with 240 s for the first two rows, and with 60 s for the last.*

So 0.8 works better than 1/2 here, and 1 shows why a margin is needed. But 0.8 rests on this one case, and is no guarantee:
in extreme made-up cases water can still be created. Near the poles no limit is enough, and the time step has to be split.

There is an open issue about this limit in the main repository: [#412](https://github.com/WAM2layers/WAM2layers/issues/412).

### Two methods agree

As a second opinion, we implemented a Lagrangian model next to the existing code, with all the same assumptions. It follows separate parcels of water
instead of using a grid. The parcels
find as much as the council's design (37.1 and 36.9%), and the maps differ by 5%. Most of that is probably because the grid [smears out the
moisture](./numerical_diffusion.md): on finer grids, the two come closer together.

So the equations are solved reasonably well. That doesn't show that they are the right equations. With 8 layers and mixing by the vertical wind, the
same parcels find 44%, with 22% misplaced: the assumptions matter more than the method.

![Maps of the sources according to cells and parcels, and their differences](_static/exploration/two_methods.png)

*Top: cells, parcels with the same assumptions, and parcels with eight layers that are mixed by the vertical wind. Bottom: the differences, and what
happens to all tagged rain.*

## What we don't know

- **Is any version closer to the real atmosphere?** We need a comparison with a weather model that
  tags its own water.
- **What should `kvf` be?** And should it depend on the weather?
- **Where does the unexplained water come from?** Partly from ERA5, partly from our wind limit, and perhaps partly because we only see the weather
  once per hour. A small weather model in which water can't appear could separate these.
- **Where does the rest of the rain come from?** For the Eifel case, about half of it came in over the edge of the map.
- **Do these numbers hold elsewhere?** We looked at one flood in detail, and only briefly at other places.
- **Do CMIP results make sense?** With the repairs the data runs through the model and the wind has the right direction, but we have nothing to compare the results with.
- **What do users want?** We didn't ask any. If you use WAM2layers, please [tell
  us](https://github.com/WAM2layers/WAM2layers/discussions).

## Background

The most important results are on this page, because we may remove the exploration branches at some point. Until then, the
full reports are in the fork:

| Round | Report | Code |
|---|---|---|
| Guided exploration | [Findings](https://github.com/Peter9192/WAM2layers/blob/trailblaze/trailblaze/FINDINGS.md) | [#26](https://github.com/Peter9192/WAM2layers/pull/26) |
| Nine explorers | [Comparison](https://github.com/Peter9192/WAM2layers/blob/trailblaze/trailblaze/COMPARISON.md) | #27 to #35 |
| Council | [Result](https://github.com/Peter9192/WAM2layers/blob/trailblaze/trailblaze/COUNCIL.md) and [design](https://github.com/Peter9192/WAM2layers/blob/trailblaze/trailblaze/council/LAYOUT.md) | #36 to #49 |

More on the sensitivity tests is in the [error budget](https://github.com/Peter9192/WAM2layers/blob/explore/right-answer/REPORT.md), on
the range of the results on the [sceptic's page](https://github.com/Peter9192/WAM2layers/blob/council/together/docs/council/wings/sceptic.md),
on the parcels on the [scientist's page](https://github.com/Peter9192/WAM2layers/blob/council/together/docs/council/wings/scientist.md), and on
forward against backward in the [experiments](https://github.com/Peter9192/WAM2layers/tree/trailblaze/trailblaze/council/experiments).

Six agents, in the roles of six earlier ones, checked the first version of this page against those reports.
