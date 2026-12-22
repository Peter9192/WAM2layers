# wherefrom

Follow tagged material through a grid of stocks and flows, forward or backward in time.

You know how much there is in every cell of a grid, and how much flows between the cells: water in
a lake, air in a valley, salt in groundwater, or moisture in the atmosphere. `wherefrom` answers
two questions. Where does the material that enters *here* end up? And where did the material that
leaves *there* come from?

```python
import numpy as np
from wherefrom import Flows, trace

# A canal of 5 cells: 2 m3/s comes in on the left, and goes out on the right
volume = np.full((1, 1, 5), 1000.0)  # (layer, y, x)
x = np.zeros((1, 1, 6))              # flow through the sides of the cells, to the right
x[..., 1:5] = 2.0
entering, leaving = np.zeros((2, 1, 1, 5))
entering[..., 0] = 2.0
leaving[..., 4] = 2.0
canal = Flows(x, np.zeros((1, 2, 5)), entering=entering, leaving=leaving)

steps = trace([volume] * 101, [canal] * 100, dt=60.0, tag=1.0)
print(sum(step.left.sum() for step in steps), "m3 of the new water has left the canal")
```

Trace back from the end with `trace(..., backward=True)`; then `tag` marks what leaves, and
`step.left` tells where that had entered. If the budget is closed, both directions give the same
answer, to the last digits. See `examples/lake.py`: three rivers and one intake.

- `step` does a single time step, for data that doesn't fit in memory.
- `infer_exchange` finds the flow between layers, if you only know the horizontal flows and the
  change in the stocks.
- `to_faces` converts flows at cell centres. `courant_number` tells if your time step is small enough.

**How it works.** Everything in a cell is perfectly mixed, and a flow takes along the share of the
cell where it comes from (the donor cell or upwind scheme). That is simple, never gives negative
amounts if the Courant number is below 1, and works in both directions. The price is that sharp
edges get blurred. Every bit that is lost or added because of a limit is reported in the result.

**Use something else** if you need sharp fronts or chemistry (a full transport model), individual
paths ([Parcels](https://parcels-code.org), [OceanTracker](https://pypi.org/project/oceantracker/)),
or stocks and flows without a grid ([flodym](https://pypi.org/project/flodym/)).

Only numpy is needed. Grids must have rows, columns and layers.
