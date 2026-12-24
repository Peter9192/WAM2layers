# What we learned from exploring

In December 2026 we took WAM2layers apart, to find out where it could go. We rebuilt the
model in many ways, some of them extreme, and compared each version with the current one.
This page tells what we asked, what we learned, what we want to adopt, and what we still
don't know.

Nothing here has been decided for WAM2layers as a whole. It is the plan for one fork
([Peter9192/WAM2layers](https://github.com/Peter9192/WAM2layers)), and an invitation to
discuss it.

```{admonition} In short
- **The current code does what it is meant to do.** Independent versions give the same
  results, apart from a list of bugs that we can explain.
- **How the two layers mix (`kvf`) is by far the largest uncertainty we tested.** It matters
  much more than the numerical scheme.
- **Backward tracking finds more than forward tracking.** The main reason is water that
  appears in ERA5 without a cause, which the model treats differently in the two directions.
- **The model can be about five times faster** and a lot smaller, in plain numpy.
- **None of this shows that the answers are right.** For that, we need a model that tags its
  own water.
```

## How we worked

Almost all of the work was done by AI agents (Claude), with Peter Kalverla asking the
questions and drawing the conclusions. There were three rounds:

1. **Trailblazing.** One agent improved the existing code step by step: bugs, any number of
   layers, other numerical schemes, a new structure.
2. **Nine explorers.** Each started from the original code and took one question to its
   extreme. What is the simplest code that does the same? How wrong are we? What if the data
   is the bottleneck? Which API do users want? And the same for Rust, JAX, graphics cards,
   coupling with other models, and separate packages.
3. **A council.** Nine characters, such as a purist, a sceptic and a maintainer, had to agree on
   one new design. They built it, and then each built something on top of it.

Please keep three things in mind when reading the results:

- All agents are copies of the same AI, and they read parts of each other's work. When they
  agree, that is weak evidence. We rely on measurements, and the most important ones were
  repeated separately.
- Most numbers come from **one case**: the rain in and around the Eifel on 13 and 14 July
  2021, tracked back over two weeks, with ERA5 at 0.25° and usually steps of 480 seconds.
  Other cases can give other numbers.
- "Misplaced" is the part of the source that you would have to move to turn one map into the
  other. It measures a difference between two versions, not an error.

## What we learned about the science

### Mixing between the layers matters most

The model calculates the net flux between the two layers from the water balance, and then
adds extra exchange in both directions. The parameter `kvf` sets how much, and we use 3. That
value was found by trial and error, on cells of 1.5 degrees
([Van der Ent et al., 2014](https://doi.org/10.5194/esd-5-471-2014)).

| Change, for the Eifel case | Misplaced |
|---|---|
| `kvf` of 0, 1 or 10 instead of 3 | 20, 9 or 9% |
| 8 layers instead of 2 | 17 to 30% |
| Input every 6 hours instead of every hour | 5% |
| A more accurate numerical scheme | 5% |
| No wind limit at 480 s (see below) | 2% |

We varied six assumptions in the new design, and looked at the part of the rain that can be traced to
evaporation on the map. With our usual values this is 37%, and with other reasonable values it is 34
to 53%. Our usual `kvf` gives nearly the lowest number of all.

![Map of the sources of the rain, and the range of the results](_static/exploration/eiffel_range.png)

*Dark blue areas are a main source of the rain in every run; hatched areas only in some.
Below: the range of the results, and which assumption matters most. Not included: a run with 8 layers
without mixing (48%, where 4 layers gave 45%), so the upper end is probably too low.*

We also looked for a physical reason for `kvf`. If we derive the exchange from the vertical wind, we get
about 0.26 instead of 3. That is probably too low, because showers and turbulence are smaller than a grid
cell. So we don't know the right value, but it deserves more attention than the numerics.

### Forward and backward don't agree, and we know why

Rain in B that evaporated in A should be the same amount, whether you track forward from A or
backward from B. We checked this for all pairs of grid cells in the Eifel case. Backward
tracking finds 8.9% more. Nearby it hardly matters (1% within 100 km), but at 2000 to
4000 km it is 23%.

![Maps of the difference between backward and forward tracking](_static/exploration/forward_backward.png)

*How much more backward tracking finds than forward tracking, for each place where water
evaporated (left) and where it rained out (right).*

The main cause is that **the water balance of ERA5 doesn't close.** Suppose a cell holds 10 mm, and an hour later
12 mm, while wind, rain and evaporation explain only 1 mm. Then 1 mm has appeared without a
cause. This is normal for a reanalysis, because it is corrected towards observations. In
ERA5 it is strongest around 9 and 21 UTC, probably because a new assimilation window starts there.

- *Forward*, the model gives this water no tag. That makes sense: we don't know its origin.
- *Backward*, the model treats it as if it had been there all along. So its share
  goes to evaporation elsewhere, and more so the farther the water travels.

When both directions follow the same rule, the difference disappears: on a grid of 1° it went from
5.7% to 0.003%, and to zero when two smaller details were also equal.

For the Eifel case, 16% of the rain then has no known cause. That is a small difference between
two large numbers: added up over all steps along the way, water equal to 133% of the rain appears and 117%
vanishes.

### The wind limit has room to loosen

To stay stable, the model lets the wind move at most half of the water in a cell per step.
This is a deliberate safety margin: it keeps the storage positive, also when the vertical flux takes
away more. If the wind is stronger, it is slowed down. At 0.25° and 480 seconds this happens in 8% of the cells.

Our tests suggest that there is some room. This table shows how much is misplaced compared with a short step:

| Time step | Limit 1/2 (now) | 0.8 | 1 |
|---|---|---|---|
| 480 s | 2.3% | 0.2% | 0.2% |
| 600 s | 5.8% | 0.6% | 0.3% |
| 900 s | 16% | 4.6% | 16%, and a lot of water is created |

So 0.8 works better than 1/2 here, and 1 shows why a margin is needed. The limit also belongs together
with the recent repair of the vertical flux
([#542](https://github.com/WAM2layers/WAM2layers/pull/542)). For one pair of regions, backward found 11.9%
more than forward before that repair. With the repair alone this becomes 15.7%, and with a limit of 1 as well 3.8%. We
haven't tested that with 0.8.

### Two methods agree

As a second opinion, we followed separate parcels of water, with code that shares nothing with the
grid model. With the same assumptions, both find the same amount (36.9 and 37.1%). The
maps differ by 5%, mostly because the grid [smears out the moisture](./numerical_diffusion.md).

This shows that we solve the equations well. It doesn't show that these are the right equations:
both methods use the same ERA5 data and the same assumptions.

## What we learned about the code

- **xarray inside the time loop makes the model slow, not Python itself.** Tracking the Eifel case takes 71
  seconds now, and 8 to 18 seconds in plain numpy. Numba or JAX take 5 to 6 seconds, and Rust 2.
- **One step can serve both directions.** Everybody who rebuilt the step ended up there. Backward is
  forward with the time reversed, and with rain and evaporation swapped.
- **It helps to split the step in two:** first work out how much water moves from where to where, and then
  let the tag move along. All physics is in the first part.
- **The model can be much smaller.** The simplest version has 230 lines of code for tracking, but
  users have to write a short Python script instead of a config file.
- **Our tests missed things.** You could remove the limit on the vertical flux and all tests would
  still pass. ERA5 rarely reaches these limits, so we need made-up extreme weather to test them.

We also found a number of bugs. Some are fixed already; the others are in the
[plan](https://github.com/Peter9192/WAM2layers/blob/develop_next/PLAN.md). The most important one is for users of **CMIP data**:
files that run from south to north probably make the water move in the wrong north-south direction, without an
error. We only confirmed this with artificial files, so we want to check a real one first.

## What we want to adopt

1. **Fix the bugs**, each in its own small change, with a test.
2. **Make the wind limit a setting**, with 0.8 as the default and 1/2 for the old results. First we want to
   ask the people who chose 1/2 whether there were more reasons for it.
3. **One step in plain numpy**, for both directions. The results stay the same.
4. **Split that step in two**: the transport of all water, and the tag that moves with it. The time loop stays, and the code should read as
   physics: advect, exchange, mix, rain out, evaporate.
5. **The same rule for unexplained water in both directions**, reported as its own term. This changes results: for the Eifel
   case the part that is found goes from 42 to 37%.
6. **Python functions first.** Data goes in and comes out as normal xarray datasets, and each result
   remembers the version and settings that made it. Complete scripts for ERA5 and CMIP can then replace
   the config file and the command line. That is a big change for users, so upstream it needs a
   discussion first, and a new major version.
7. **Test with cases that have a known answer**, and by making mistakes on purpose.

The best demonstrations will get a page in this documentation, outside the package itself. For example: how
sensitive results are to `kvf`, a map on which you can click a region to see its sources, and a game in which you try to
make it rain in the right place.

## What we leave out

| Idea | What it gave | Why not |
|---|---|---|
| Rust | the fastest version, and it runs in a browser | numpy is fast enough, and a second language is hard to maintain. Fine for a demonstration |
| JAX | derivatives, and hundreds of regions at once | large packages, and another way of thinking. Also fine for a demonstration |
| A standard model interface (BMI) | coupling with other models really works | most users don't need it; one small class is enough if somebody asks |
| Five separate packages | only the tracking step is useful to others | too much to maintain |
| A stored table of all moved water | elegant, and both directions agree exactly | harder to read and to change. We'll explain it on a page of its own |
| More accurate numerical schemes in the core | less smearing (5%) | harder to read, and with flux limiters the two directions no longer match exactly. They remain possible later |
| Correcting the winds until the balance closes | nothing is left unexplained | it invents wind, and can hide errors in the data |
| A library that registers every run | every figure can be repeated | it gets in the way of researchers. We keep the part that needs no effort: settings inside the output |

## What we don't know

- **Is any version closer to the real atmosphere?** We need a comparison with a weather model that
  tags its own water.
- **What should `kvf` be?** And should it depend on the weather?
- **Where does the unexplained water come from?** Partly from ERA5 itself, and perhaps partly because we only see the weather
  once per hour. A small weather model in which water can't appear could separate the two.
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

The [error budget](https://github.com/Peter9192/WAM2layers/blob/explore/right-answer/REPORT.md) has more on the
numbers in the first table, and the [sceptic's
page](https://github.com/Peter9192/WAM2layers/blob/council/together/docs/council/wings/sceptic.md) on the range of the results.
