# A flexible grid for WAM2layers: exploration, 31 December 2026

## Advice

**Describe a grid as cells and faces, in one small dataclass. Keep it inside WAM2layers first, and keep the solvers outside it.** Make it a package only if a second model wants to use it.

A face is the side that two cells share. If we know how much water moves through each face, the solver doesn't need to know what the grid looks like:

```python
def advect(fraction, flow, grid):
    """Return how the tracked water changes by the wind: a tracked part of the water moves along."""
    # A positive flow goes from the first to the second cell of a face
    moves = np.maximum(flow, 0) * fraction[grid.first]
    moves += np.minimum(flow, 0) * fraction[grid.second]
    return grid.receive @ moves  # for each cell: what enters, minus what leaves
```

This gave the same result as our `advect`, and worked unchanged on latitude-longitude, Lambert and HEALPix. The grid holds `area`, `first`, `second`, `normal` (length and direction of each face), `edge` (cells where water leaves the domain), and `receive` (a sparse matrix that adds up the faces of each cell). `flow` is made once per interval, from `fx` and `fy`.

**Where do solvers go?** With the consumer. A solver needs our physics (mixing, rain, limits), and `advect` is three lines once the grid exists. A package with solvers competes with FiPy and Clawpack, and has to be maintained. The package would have: make a grid, flow through faces, add up faces, and perhaps the gradient in a cell.

**CERRA doesn't have to wait for this.** For a grid with rows and columns, our present code only needs `area`, `dx` and `dy` for each cell, and wind that follows the grid. That is the smallest step (design A).

## Where we depend on the grid now

| Place | What it really needs |
|---|---|
| `get_cell_sizes` (`utils/grid.py`), used in tracking, preprocessing and report | area of cells, length of sides |
| `advect` (`np.roll`, slices, `periodic`) | which cells are neighbours |
| `divergence` (`transport.py`) | the same neighbours, and length of sides. It is the same sum over faces as in `advect`, written a second time |
| `find_edge`, `periodic`, `is_global`, `in_one_piece` | which cells have a side without a neighbour |
| `limit` | how much leaves a cell. Now an estimate from the wind in the cell itself |
| `read_shapefile`, `in_box` | corners, or centres, of cells |
| `check_input`, `add_bounds`, names of dimensions in files | names and steps of the coordinates |
| figures, report | shape of the map. **The most work for grids without rows and columns**: the report stores rows and columns |

`split`, `redistribute`, `make_it_fit`, `divide_over_layers` and `get_budget` don't care: they work per cell.

## Designs

| | Grids | Reading `advect` | Effort |
|---|---|---|---|
| **A. Plain functions, with rows and columns.** `area`, `dx` and `dy` may differ for each cell | latitude-longitude, Gaussian, Lambert (CERRA, NARR, HRRR) | as now: `np.roll` and slices | small |
| **B. Cells and faces** (advice) | all of these, HEALPix, ICON | as above. The reader learns one idea: faces | medium |
| **C. An object that hides the faces**: `grid.advect(fraction, flow)` | as B | shortest, but the physics is out of sight | medium |
| **D. Write the equation**, as in FiPy: `TransientTerm() + ConvectionTerm(...) == ...` | what that package supports | like mathematics, but the numerics are hidden | large, and a heavy dependency |

A and B can follow each other: B can be made from the corners of A.

## Existing packages

Release dates are from PyPI, features from their source code or README today, except where it says *memory*. I ran none of them, except healpy for corners.

| Package | Latest release | Fits? |
|---|---|---|
| **uxarray** | 30 Dec 2026 | Best source of grids: reads ICON, MPAS and UGRID, has `from_healpix` and `from_structured`, and which cells share an edge. Its `divergence` is from derivatives, not a sum over faces, so probably not conserving. Use it to *make* our grid, not to calculate |
| **Landlab** | 3 Dec 2026 | Closest in idea: a grid object with links, faces and net flux, and models on top. Raster, hexagonal, Voronoi and icosphere. No latitude-longitude or HEALPix class seen. Made for landscapes |
| **xgcm** | 15 Dec 2026 | Differences and means on rows and columns, with metrics. Fits A only |
| **FiPy** | 18 Jun 2026 | Finite volumes, with upwind and Van Leer terms. Flat meshes; I saw nothing for a map on a sphere |
| **Clawpack** | 7 Dec 2026 | Good schemes, Fortran inside, own time loop (*memory*) |
| **GT4Py** | 22 Dec 2026 | Fast stencils, also unstructured (*memory*). Too much machinery for our readers |
| Firedrake, Devito | Oct, Aug 2026 | Write equations; finite elements and finite differences. Heavy (*memory*) |
| xESMF, xdggs, healpy | Nov 2025, Sep and Oct 2026 | Regridding, selecting cells, HEALPix numbers. Tools beside it |

I didn't find a small package that does just this for a sphere, but one search of GitHub gave nothing useful, so that isn't proof.

## Measured

Scripts and output are in this folder. `ours.py` needs preprocessed files of the Eiffel example.

**Against our code** (`ours.py`, 121 by 321 cells, two layers)
- `advect`: differences up to 4e-16, periodic or not. One day of Eiffel with `track`: up to 7e-15 mm.
- Time per call: ours 0.75 ms, faces 0.57 ms if the flow is known, and 1.80 ms if it is made again each time. The day of Eiffel took 0.80 instead of 0.48 s, because `limit` changes the flow in every step. With 1.14 million cells (the size of CERRA) a call takes 35 to 47 ms, against 38 for ours. That grid was made up.

**A blob in a wind that turns around the earth** (`blob.py`). Expected distance is 1.

| Grid | upwind | less diffusion (`mc`) | kept |
|---|---|---|---|
| Lambert, 22 km | 0.9993 and 0.9998 | 0.9997 and 1.0001 | 99.9%, the rest left at the edge |
| latitude-longitude 1.5° | 0.9999 | 0.9999 | exact |
| the same at 3°, over the pole | 0.983 | 0.998 | exact. 3822 steps |
| HEALPix, 1.8° | 0.9995 | 0.9998 | exact |
| the same, over the pole | 1.0008 | 1.0001 | exact. 252 steps for half the distance |

**Other solvers with the same grid**
- *Second scheme*: `mc` works on all three grids, but takes about 15 lines and up to 10 times as long. On HEALPix it goes slightly below zero (-2e-5).
- *Matrix*: the same step as a sparse matrix takes 0.33 ms, and 5 ms to make. The answer is the same (9e-16).
- *Implicit*: one step of an hour took 0.05 s for the lower layer, where the wind moves up to 5.6 times the water in a cell. Fractions stayed between 0 and 1. But this left out the exchange between layers, so some cells ended with negative water. It shows that the interface fits, not that the solver is good.

## Watch out

- **HEALPix makes water by itself.** With 30 mm of water and a wind of 40 m/s that should give none, up to 5 mm per day appears in some cells (0.2 to 0.5 on average, at the finest grid). That maximum doesn't get smaller on finer grids, probably at the seams between the 12 base tiles. On latitude-longitude it's below 0.1 at 1°. The mean of two cells isn't good enough there. Better weights are needed, and they would go into `flow` only.
- **`limit` is the real obstacle in B.** It works with the wind per cell and changes per step. With the dynamic timestep, already in `PLAN.md`, it isn't needed, and the flow is made once.
- **Wind direction**: B takes true eastward and northward wind. Data that follows its own grid must be turned first, or used as flow directly.

## Not tested

Rain, mixing and `close_balance` on other grids; real data on Lambert or HEALPix; ICON; reduced Gaussian grids; regions, files and figures; more than one thread.

## Open questions

1. Is there a second user, such as INSPIRE or a colleague's model? Without one, a module of about 150 lines is cheaper than a package.
2. Is CERRA on its own grid the goal, or HEALPix and ICON as well? For the first, A is enough.
3. Is "face" a word that your readers can live with? The rest of design B depends on it.
4. Order: advice is dynamic timestep first, then `flow` through faces with identical results, then other grids.
