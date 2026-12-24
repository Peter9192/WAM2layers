# What we learned from exploring

In December 2026 we took WAM2layers apart, to find out where it could go. We rebuilt the
model in many ways, some of them extreme, and compared each version with the current one.
This page tells what we learned, what we want to adopt, and what we still don't know.

Nothing here has been decided for WAM2layers as a whole. It is the plan for one fork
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

## What we want to adopt

| Plan | Changes results? |
|---|---|
| **Fix the bugs**, each in its own small change, with a test | some do |
| **Make the wind limit a setting**, with 0.8 as the default and 1/2 for the old results. First we want to ask the people who chose 1/2 whether there were more reasons for it | yes |
| **One time step in plain numpy**, for both directions | no |
| **Split that step in two**: the transport of all water, and the tag that moves with it. The time loop stays, and the code should read as physics: advect, exchange, mix, rain out, evaporate | no |
| **The same rule for unexplained water in both directions**, reported as its own term | yes: for the Eifel case, the part of the rain that we can trace goes from 42 to 37% |
| **Python functions first.** Data goes in and comes out as normal xarray datasets, and each result remembers the version, settings and input that made it | no |
| **Test with cases that have a known answer**, and by making mistakes on purpose | no |

Complete scripts for ERA5 and CMIP can later replace the config file and the command line. That makes the package much
smaller, but it has a price: old config files stop working, and users need to write or adapt a short Python script.
Two of the explorers advised to keep a thin command line for this reason. In the main repository, this needs
a discussion first, and a new major version.

The best demonstrations will get a page in this documentation, outside the package itself. For example: how
sensitive results are to `kvf`, or a map on which you can click a region to see its sources. These pages come without
support: if one breaks and nobody repairs it, we remove it.

## How we worked

Almost all of the work was done by AI agents (Claude), with Peter Kalverla asking the
questions and drawing the conclusions. There were three rounds:

1. **Trailblazing.** One agent improved the existing code step by step: bugs, any number of
   layers, other numerical schemes, a new structure.
2. **Nine explorers.** Each started from the original code and took one question to its
   extreme. What is the simplest code that does the same? How wrong are we? What if the data
   is the bottleneck? Which API do users want? And the same for Rust, JAX, graphics cards,
   coupling with other models, and separate packages.
3. **A council.** Nine characters, such as a purist, a sceptic and a maintainer, made three competing
   designs. A neutral architect combined them, and wrote down who disagreed. Then each character built
   something on top of the result. We call that result "the new design" below.

Please keep three things in mind when reading the results:

- All agents are copies of the same AI, and they read parts of each other's work. When they
  agree, that is weak evidence. We rely on measurements.
- Most numbers come from **one case**: the rain in and around the Eifel on 13 and 14 July
  2021, tracked back over two weeks, with ERA5 at 0.25° and usually steps of 480 seconds.
  Other cases can give other numbers.
- "Misplaced" is the part of the source that you would have to move to turn one map into the
  other. It measures a difference between two versions, not always an error.

## What we learned about the science

### The vertical matters most

The model calculates the net flux between the two layers from the water balance. On top of that it
adds mixing in both directions: `kvf` times the size of the net flux. So where there is no net flux there is no
mixing, and errors in the water balance turn into mixing. We use a `kvf` of 3. That
value was found by trial and error, on cells of 1.5 degrees
([Van der Ent et al., 2014](https://doi.org/10.5194/esd-5-471-2014)).

| Change, for the Eifel case | Misplaced |
|---|---|
| `kvf` of 0, 1 or 10 instead of 3 | 20, 9 or 9% |
| 8 layers instead of 2, with four kinds of mixing | 17 to 30% |
| Input every 6 hours instead of every hour | 5% |
| Less smearing by the numerical scheme | 5% |
| No wind limit (see below) | 2% |
| All numerical errors together, with a time step of **1200 s** | 27% |

The last row is a warning for users: with such a long step the model finds 56% of the
rain instead of 42%, and only gives a warning. At 0.25°, use 480 seconds or less.

We also varied six assumptions in the new design, up to physical extremes such as no mixing and complete mixing. The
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
can even find more than 100% of the rain. That is why we want to report this term, and not hide it.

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

The limit also belongs together with the recent repair of the vertical flux
([#542](https://github.com/WAM2layers/WAM2layers/pull/542)). For one pair of regions, that repair alone increased the
difference between backward and forward from 12 to 16%. So we'd like to release both together.

### Two methods agree

As a second opinion, we followed separate parcels of water, with separate code but the same data and assumptions. The parcels
find as much as the new design (37.1 and 36.9%), and the maps differ by 5%. Most of that is probably because the grid [smears out the
moisture](./numerical_diffusion.md): on finer grids, the two come closer together.

So the equations are solved reasonably well. That doesn't show that they are the right equations. With 8 layers and mixing by the vertical wind, the
same parcels find 44%, with 22% misplaced: the assumptions matter more than the method.

## What we learned about the code

- **xarray inside the time loop makes the model slow, not Python itself.** Tracking the Eifel case takes 71
  seconds now, and 8 to 18 seconds in the fastest numpy versions. The new design, which is closest to our plan, took about 25. Some
  versions use more memory. Preprocessing (48 seconds) comes on top, and can be about twice as fast.
- **One step can serve both directions.** Backward is forward with the time reversed, and with rain and evaporation
  swapped, once unexplained water is treated alike.
- **The model can be much smaller.** The simplest version has 600 lines of code for preprocessing and tracking, where the same parts now have
  almost 3000, and needs 5 packages instead of 19. But it can do less.
- **Our tests missed things.** You could remove the limit on the vertical flux and all tests would
  still pass. ERA5 rarely reaches that limit, so we need made-up extreme weather to test it.

We also found a number of bugs. Some are fixed in the fork; the others are in the
[plan](https://github.com/Peter9192/WAM2layers/blob/develop_next/PLAN.md). The most important one is for users of **CMIP data**:
files that run from south to north probably make the water move in the wrong north-south direction, without an
error. We only confirmed this with artificial files, so we want to check a real one first.

## What we leave out

| Idea | What it gave | Why not |
|---|---|---|
| Rust | the fastest version on a normal processor, and it runs in a browser | numpy is fast enough, and a second language is hard to maintain. Fine for a demonstration |
| JAX | derivatives (how the result responds to each input), and hundreds of regions at once | large packages, and another way of thinking. Fine for a demonstration |
| Tracking on a graphics card | a complete run after each click | a second version of the numerics. Fine for a demonstration |
| Compiled code for decades of global data | many regions at once, and 40 years within reach | few users need it now, and it adds much code |
| A standard model interface (BMI) | coupling with other models really works | most users don't need it; one small class is enough if somebody asks |
| Five separate packages | the tracking step is useful to others, and perhaps the code that appends to netCDF files | too much to maintain |
| A stored table of all moved water | one table answers the question for every region, in both directions | harder to read and to change. We'll explain it on a page of its own |
| More accurate numerical schemes | less smearing, for about the same computing time | harder to read, and needs compiled code to be fast. With most of them the two directions no longer match exactly. They remain possible later |
| Correcting the winds until the balance closes | less water is left unexplained, and it handles lasting errors better | it invents wind, and can hide errors in the data |
| A library that records every run | every figure can be repeated | 1150 lines without an owner. We keep the part that needs no effort: version, settings and input inside the output |

## What we don't know

- **Is any version closer to the real atmosphere?** We need a comparison with a weather model that
  tags its own water.
- **What should `kvf` be?** And should it depend on the weather?
- **Where does the unexplained water come from?** Partly from ERA5, partly from our wind limit, and perhaps partly because we only see the weather
  once per hour. A small weather model in which water can't appear could separate these.
- **Where does the rest of the rain come from?** For the Eifel case, about half of it came in over the edge of the map.
- **Do these numbers hold elsewhere?** We looked at one flood in detail, and only briefly at other places.
- **Do CMIP results make sense?** The data runs through the model, but we have nothing to compare it with.
- **What do users want?** We didn't ask any. If you use WAM2layers, please [tell
  us](https://github.com/WAM2layers/WAM2layers/discussions).

## Where to find the details

Everything is kept in the fork, for reference. The numbers on this page come from these reports:

| Round | Report | Code |
|---|---|---|
| Trailblazing | [Findings](https://github.com/Peter9192/WAM2layers/blob/trailblaze/trailblaze/FINDINGS.md) | [#26](https://github.com/Peter9192/WAM2layers/pull/26) |
| Nine explorers | [Comparison](https://github.com/Peter9192/WAM2layers/blob/trailblaze/trailblaze/COMPARISON.md) | #27 to #35 |
| Council | [Result](https://github.com/Peter9192/WAM2layers/blob/trailblaze/trailblaze/COUNCIL.md) and [design](https://github.com/Peter9192/WAM2layers/blob/trailblaze/trailblaze/council/LAYOUT.md) | #36 to #49 |

More on the first table is in the [error budget](https://github.com/Peter9192/WAM2layers/blob/explore/right-answer/REPORT.md), on
the range of the results on the [sceptic's page](https://github.com/Peter9192/WAM2layers/blob/council/together/docs/council/wings/sceptic.md),
on the parcels on the [scientist's page](https://github.com/Peter9192/WAM2layers/blob/council/together/docs/council/wings/scientist.md), and on
forward against backward in the [experiments](https://github.com/Peter9192/WAM2layers/tree/trailblaze/trailblaze/council/experiments).

Six agents, in the roles of six earlier ones, checked this page against those reports.
