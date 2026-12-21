---
file_format: mystnb
kernelspec:
  name: python3
---

# Other numerical schemes

```{warning}
The schemes on this page are **experimental**. They have not been used in published
studies with WAM2layers yet, and they may change or disappear in a later version. The
default, `upwind`, is the scheme that all results so far were made with. For now, use the
other schemes to check how sensitive your results are to the numerical scheme, not as a
replacement.
```

The page about [numerical diffusion](./numerical_diffusion.md) shows that WAM2layers
smears out tracked moisture as it moves. That comes from the numerical scheme: the rule
that decides how much tracked moisture moves from one grid cell to the next in each
timestep. With the setting `advection_scheme` you can choose another rule:

```yaml
advection_scheme: mc  # or upwind (the default), minmod, van_leer, superbee, mpdata
```

This page explains, without much mathematics, what these schemes do differently, and
shows what that means for a blob of moisture.

## The effect on a blob of moisture

The movie repeats the experiment from the page about numerical diffusion with each of
the schemes: a blob of moisture moves with a diagonal wind of 10 m/s for one day, on a
grid of 0.25° with timesteps of 600 seconds, and then back again for one day. In a
perfect model it would keep its shape, and end exactly as it started. The dashed circle
shows where the blob would be in that case.

```{code-cell} python3
:tags: [remove-input]

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LinearSegmentedColormap

from wam2layers.tracking import core

CELL = 27.8  # size of the grid cells in km (0.25 degrees)
TIMESTEP = 600  # s
N_STEPS = 144  # one day
C = 10 * TIMESTEP / (CELL * 1000) / np.sqrt(2)  # diagonal wind of 10 m/s
START_VARIANCE = 3**2  # in grid cells
SHOWN = ["upwind", "minmod", "van_leer", "mc", "superbee", "mpdata"]

x = np.arange(-24, 52)
y = np.arange(44, -25, -1)  # like latitude, from north to south


def advect(s, u, v, scheme):
    """The change of s in one step; mass 1 per cell, so u and v are Courant numbers."""
    if scheme == "upwind":
        return core.horizontal_advection(s, u, v)
    if scheme.startswith("mpdata"):
        nonoscillatory = scheme == "mpdata"  # mpdata_plain: without this option
        return core.mpdata_advection(s, u, v, np.ones(s.shape), 1, True, nonoscillatory)
    return core.limited_advection(s, u, v, np.ones(s.shape), 1, scheme)


def simulate(scheme):
    """Track a blob forward and then backward, and return all steps."""
    s = np.exp(-(x**2 + y[:, None] ** 2) / (2 * START_VARIANCE))
    u = v = np.full(s.shape, C)  # through the east and the south side of each cell
    steps = [s]
    for direction in [1] * N_STEPS + [-1] * N_STEPS:
        s = s + advect(s, direction * u, direction * v, scheme)
        steps.append(s)
    return steps


blues = LinearSegmentedColormap.from_list(
    "blues", [(0, "#ffffff"), (0.2, "#84b9f3"), (1, "#0e3d7e")]
)
fig, axes = plt.subplots(2, 3, figsize=(12, 7.4), layout="constrained")
angle = np.linspace(0, 2 * np.pi, 100)
results, images, circles = [], [], []
for ax, scheme in zip(axes.flat, SHOWN):
    results.append(simulate(scheme))
    images.append(
        ax.pcolormesh(x * CELL, y * CELL, results[-1][0], cmap=blues, vmin=0, vmax=1)
    )
    circles += ax.plot([], [], "--", color="#666666", lw=1.5)
    ax.set(title=scheme, aspect="equal")
    ax.spines[["top", "right"]].set_visible(False)
for ax in axes[1]:
    ax.set_xlabel("Distance (km)")
for ax in axes[:, 0]:
    ax.set_ylabel("Distance (km)")
fig.colorbar(images[0], ax=axes, label="Tracked moisture (start = 1)", shrink=0.6)


def draw(step):
    position = min(step, 2 * N_STEPS - step) * C  # forward, and then back again
    radius = 2 * np.sqrt(START_VARIANCE)
    for image, circle, result in zip(images, circles, results):
        image.set_array(result[step])
        circle.set_data(
            (position + radius * np.cos(angle)) * CELL,
            (position + radius * np.sin(angle)) * CELL,
        )
    direction = "Forward" if step <= N_STEPS else "Backward"
    fig.suptitle(f"{direction} tracking, after {step * TIMESTEP / 3600:.0f} hours")


draw(0)
fig.canvas.draw()
fig.set_layout_engine("none")  # keep everything in place during the movie
movie = FuncAnimation(fig, draw, frames=range(0, 2 * N_STEPS + 1, 6), interval=150)
plt.close(fig)
HTML(movie.to_jshtml(default_mode="loop"))
```

Upwind spreads the blob out in all directions. The other schemes keep it much more
together, from minmod to superbee, which keeps the edge sharpest. Superbee also
squares the blob off a little: it turns smooth slopes into steps. MPDATA keeps the
peak about as high as van Leer, but the blob gets as wide as with minmod.

### Smooth and sharp shapes

To see the differences more precisely, we move two shapes along one row of grid cells,
there and back again: a smooth bump, and a block with sharp edges.

```{code-cell} python3
:tags: [remove-input]

C = 0.2  # Courant number: the part of a grid cell that the wind crosses in one step
N_STEPS = 144  # one day of steps of 600 s, with 10 m/s on a grid of 0.25 degrees
SCHEMES = ["upwind", "minmod", "van_leer", "mc", "superbee", "mpdata"]
COLOURS = ["#0e3d7e", "#2a9d8f", "#e9c46a", "#e76f51", "#9b2226", "#7b2cbf"]

# Lax-Wendroff is the correction without a limiter. It is not a setting, because it
# oscillates, but it shows why the limiters are there.
core.LIMITERS["lax_wendroff"] = lambda r: 1 + 0 * r

x = np.arange(-40, 41)
shapes = {
    "Smooth bump": np.exp(-(x**2) / (2 * 4**2)),
    "Block with sharp edges": (abs(x) <= 6).astype(float),
}


def round_trip(start, scheme):
    """Move a row of moisture one day with the wind, and one day back."""
    s = np.array([start, start, start])  # three rows, to have a grid in y
    u, v = np.full(s.shape, C), np.zeros(s.shape)
    for direction in [1] * N_STEPS + [-1] * N_STEPS:
        s = s + advect(s, direction * u, v, scheme)
    return s[1]


def spread(s):
    """The standard deviation of the position, in grid cells."""
    return np.sqrt(np.average(x**2, weights=np.maximum(s, 0)))


fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, layout="constrained")
results = {}
for column, (title, start) in enumerate(shapes.items()):
    for row, schemes in enumerate([["lax_wendroff", "upwind"], SCHEMES]):
        ax = axes[row, column]
        ax.fill_between(x, start, color="#dddddd", label="Start (and perfect result)")
        for scheme in schemes:
            result = round_trip(start, scheme)
            results[title, scheme] = result
            colour = (
                "#888888" if scheme == "lax_wendroff" else COLOURS[SCHEMES.index(scheme)]
            )
            style = ":" if scheme == "lax_wendroff" else "-"
            label = "Lax-Wendroff (no limiter)" if scheme == "lax_wendroff" else scheme
            ax.plot(x, result, style, color=colour, lw=2, label=label)
        ax.axhline(0, color="black", lw=0.5)
        ax.set(xlim=(-25, 25), ylim=(-0.25, 1.15))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, column].set_title(title)
    axes[1, column].set_xlabel("Position (grid cells)")
for row in range(2):
    axes[row, 0].set_ylabel("Tracked moisture")
    axes[row, 0].legend(frameon=False, fontsize=9, loc="upper left")
plt.show()
```

The top row shows the two simplest schemes. **Upwind** (blue) keeps the right total
amount and never makes negative values, but it smears the blob out a lot. **Lax-Wendroff**
(dotted) keeps the smooth bump in shape much better, but around the sharp edges it
creates wiggles: values above the start and below zero. Negative tracked moisture is
impossible, so the model would have to correct it.

The bottom row shows the schemes with a *flux limiter*. They are as sharp as Lax-Wendroff
where the moisture changes smoothly, and fall back to upwind near peaks and edges, so
that no wiggles appear. The table gives the numbers:

```{code-cell} python3
:tags: [remove-input]

import pandas as pd

for title, start in shapes.items():
    results[title, "mpdata_plain"] = round_trip(start, "mpdata_plain")
rows = {"start": {title: start for title, start in shapes.items()}}
rows |= {
    name: {title: results[title, scheme] for title in shapes}
    for name, scheme in [("Lax-Wendroff (not a setting)", "lax_wendroff")]
    + [(scheme, scheme) for scheme in SCHEMES]
    + [("mpdata, not non-oscillatory (not a setting)", "mpdata_plain")]
}
pd.DataFrame(
    {
        (title, quantity): [f(row[title]) for row in rows.values()]
        for title in shapes
        for quantity, f in [
            ("highest value", lambda s: f"{s.max():.2f}"),
            ("lowest value", lambda s: f"{s.min():.2f}"),
            ("spread (grid cells)", lambda s: f"{spread(s):.1f}"),
        ]
    },
    index=list(rows),
)
```

All schemes keep exactly the amount of moisture they started with, in this experiment
and in real ones. MPDATA keeps the peak of the smooth bump about as high as van Leer,
but it spreads out more, because of the faint tails on both sides. Without its
non-oscillatory option (see below), it overshoots at the sharp edges of the block.

## The effect in a real case

The Eiffel example (see the quickstart) tracks rain in the region of the Eiffel floods
of July 2021 back for two weeks. The maps show where it evaporated, with upwind and with
mc, and the difference.

![Tracked evaporation for the Eiffel example with upwind and mc, and the
difference](_static/schemes_eiffel.png)

The patterns look alike, and the totals differ by about 1%. Both show the typical comma
shape: from the region, the sources first extend towards the east, and then curve
towards the south-west, over France to Spain. The difference map shows how the schemes
differ: with mc, more of the evaporation lies along this path, and less in a wide area
around it and near the region itself. Upwind smears the sources out over a larger area. Over the whole domain, 4 to 5% of the
tracked evaporation ends up in another place. This figure is not made when the
documentation is built, because the input data is too large; the script is in the
repository (`trailblaze/schemes_eiffel.py`).

## How do the schemes work?

### Upwind: take the value from where the wind comes from

The model only knows how much tracked moisture each grid cell holds, not where in the
cell it is. In each timestep, the wind carries a part $C$ of the cell into its neighbour
($C$ is the Courant number, 0.2 here). Upwind assumes that the moisture is spread evenly
over the cell, so it moves a part $C$ of the tracked moisture. That rule is simple and
robust: you can never move more than there is, so values never become negative.

The price is that any moisture that enters a cell is immediately mixed over the whole
cell. Some of it can then leave on the other side in the next step, before it could have
got there. This is the numerical diffusion from the [other page](./numerical_diffusion.md).
In the terminology of numerical methods, upwind is *first order*: if you make the grid
cells half as large, the error becomes about half as large.

### Lax-Wendroff: assume a slope within the cell

A better guess is that the moisture inside a cell is not even, but increases or
decreases towards the neighbours, along a straight line between them. If there is more
moisture on the downwind side of the cell, more than an even share crosses the side.
Lax-Wendroff adds this correction to the upwind amount. It is *second order*: half the
grid cell size gives about a quarter of the error.

The problem is at sharp edges and peaks. There, a straight line between neighbours is a
poor guess, and the correction moves too much or too little. That makes the wiggles in
the figure. This is not a matter of a better formula: a mathematical theorem (from
Godunov, 1959) says that a scheme that never creates new peaks or dips, and treats all
values in the same way, can only be first order. Any scheme that does better than upwind
has to adapt to the shape of the moisture field.

### Flux limiters: use the slope only where it is safe

A flux limiter looks at each side of a cell, and compares the slope ahead (towards the
downwind cell) with the slope behind (from the cell further upwind). If they are about
the same, the moisture changes smoothly, and the full Lax-Wendroff correction is used. If
they differ a lot, or have opposite signs (at a peak or a dip), the correction is reduced,
down to zero, so the scheme falls back to upwind there. Schemes like this are called
*TVD* (total variation diminishing): they never create new peaks or dips.

The limiters differ in how much correction they allow when the two slopes differ:

- **minmod** is the most cautious: it always takes the smaller of the two slopes. It
  smears out less than upwind, but more than the others.
- **van_leer** takes a smooth average of the two slopes. A good, safe choice.
- **mc** (monotonized central) allows more correction, and keeps smooth shapes best. A
  good choice for most cases.
- **superbee** allows the most. It keeps sharp edges sharpest, but it also steepens
  smooth slopes: in the figure, the smooth bump comes back a bit more like a block, and
  narrower than it started.

### MPDATA: undo the smearing with a second upwind step

MPDATA (Smolarkiewicz, 1984) takes another route. The smearing of upwind behaves like
diffusion, and the size of that diffusion is known (see the
[other page](./numerical_diffusion.md)). So after the upwind step, MPDATA does a second
upwind step with an invented flux that runs against the diffusion: from low towards
high values, as strong as the diffusion that the first step added. The result is
second order where the moisture changes smoothly, like Lax-Wendroff.

Because both steps are upwind, the result can never become negative, without a
limiter. It can still overshoot, a little, at sharp edges: the block in the table above.
The non-oscillatory option (Smolarkiewicz and Grabowski, 1990), which WAM2layers always
uses, reduces the second step where it would create a new peak or dip, as a limiter does.

In WAM2layers the transported quantity is the fraction of the moisture that is tracked,
carried along with all moisture. The invented flux is therefore a flux of moisture: in
kg/s, like the real one, and it carries the tracked fraction of the cell it comes from.
For other choices, such as the relative steepness used by MPDATA or the second
iteration, see the docstrings in `tracking/core.py`.

Unlike the limiters, MPDATA leaves faint tails far from the blob: where the moisture is
almost zero, the second step can't take back all that the first one spread out.

### One direction at a time

The correction looks along one direction: east-west, or north-south. When we first
applied both corrections at the same time, a round blob in a diagonal wind came back
stretched across the wind. Part of the transport goes diagonally, through the corner of
a cell, and neither correction sees it. So the schemes with a limiter now move the
moisture east-west first, and then north-south, starting from the result of the first
part. This is called *dimensional splitting*, and it takes the diagonal transport into
account. MPDATA does the same. Upwind still does both directions at once, as it always
did.

## Costs and limitations

- All limiters cost about the same: the calculation of the transport takes about twice
  as long as with upwind. For the Eiffel example, the whole run took 35 s with upwind,
  and 45 to 48 s with a limiter (minmod 45, van_leer 45, mc 46, superbee 48), so 30 to
  40% longer.
- In a test case of two weeks (the Eiffel example), 4 to 5% of the tracked evaporation
  ended up in another place than with upwind. That is more than the effect of the
  timestep, and shows that the numerical scheme is worth checking.
- MPDATA costs more: for the Eiffel example, the calculation took 65 s, against 43 s
  with mc and 22 s with upwind (measured together, on a slower run than the one
  above). Its non-oscillatory option takes about half of that. MPDATA put 3.8% of the
  tracked evaporation in another place than upwind, and 1.0% than mc.
- Tiny overshoots are still possible where the wind changes from cell to cell; the
  model corrects them, and reports them as gains and losses in the log. In our tests
  they were negligible.
- Only the horizontal transport changes. The exchange between the layers still uses the
  upwind scheme.
- Only advection is modelled, see below.

## Numerical and physical diffusion

WAM2layers assumes that all relevant transport is advection: the moisture moves with the
wind on the grid. In the real atmosphere, moisture is also mixed by motions that the grid
does not resolve: turbulence, and mesoscale motions such as convection and gravity waves.
Is that physical diffusion large compared with the numerical diffusion of the scheme?

A rule of thumb compares the two diffusion coefficients. Upwind behaves like diffusion
with a coefficient of about $u \Delta x / 2$ (see the
[other page](./numerical_diffusion.md)). For a wind of 10 m/s:

| grid | numerical diffusion (m²/s) | ratio to 50 m²/s | spread after one day |
|---|---|---|---|
| 1° (111 km) | 600 000 | 10 000 | 300 km |
| 0.25° (28 km) | 140 000 | 3 000 | 150 km |
| 0.1° (11 km) | 60 000 | 1 000 | 100 km |
| 3 km | 15 000 | 300 | 50 km |
| 1 km | 5 000 | 100 | 30 km |

The spread is one standard deviation, $\sqrt{2 D t}$, and slightly overestimated because
it leaves out the factor $1 - C$. For the physical part, the Lagrangian model FLEXPART uses
a horizontal diffusivity of 50 m²/s for turbulence in the free troposphere (Stohl et al.,
2005, section 4.4), which spreads moisture by about 3 km in a day. It adds the effect of
unresolved mesoscale motions separately, scaled with how much the wind varies between
grid points (section 4.5), so that part becomes smaller as the grid becomes finer.

So at the resolutions WAM2layers is used at, numerical diffusion is much larger than
turbulent diffusion, by a factor of 100 or more even at 1 km. The limiters reduce it, but
it stays the largest source of horizontal mixing. Turbulent mixing in the horizontal
would only matter at grid sizes of tens of metres.

Mixing that is not resolved does matter in other ways. Mesoscale motions, in particular
convection, spread moisture more than turbulence does, and a coarse grid misses them;
numerical diffusion then partly stands in for them, by accident rather than by design.
At higher resolution, the grid resolves more of these motions, but the two-layer
assumptions (well-mixed layers, a vertical flux that closes the balance) and hourly input
become the weaker points. Li et al. (2024) compared WAM2layers with FLEXPART over the
Tibetan Plateau, and recommend input with a high resolution in time rather than in space.

So less numerical diffusion is not automatically a more realistic result, but a scheme
with less of it makes the result depend less on the grid.

References:

- Smolarkiewicz, P. K.: A fully multidimensional positive definite advection transport
  algorithm with small implicit diffusion, J. Comput. Phys., 54, 325–362,
  https://doi.org/10.1016/0021-9991(84)90121-9, 1984.
- Smolarkiewicz, P. K. and Grabowski, W. W.: The multidimensional positive definite
  advection transport algorithm: nonoscillatory option, J. Comput. Phys., 86, 355–375,
  https://doi.org/10.1016/0021-9991(90)90105-A, 1990.
- Stohl, A., Forster, C., Frank, A., Seibert, P., and Wotawa, G.: Technical note: The
  Lagrangian particle dispersion model FLEXPART version 6.2, Atmos. Chem. Phys., 5,
  2461–2474, https://doi.org/10.5194/acp-5-2461-2005, 2005.
- Li, Y., Wang, C., Tang, Q., Yao, S., Sun, B., Peng, H., and Xiao, S.: Unraveling the
  discrepancies between Eulerian and Lagrangian moisture tracking models in monsoon- and
  westerly-dominated basins of the Tibetan Plateau, Atmos. Chem. Phys., 24, 10741–10758,
  https://doi.org/10.5194/acp-24-10741-2024, 2024.
