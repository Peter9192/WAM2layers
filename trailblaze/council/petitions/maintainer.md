# Petition of the maintainer: the same in six lines less

**Why.** I was asked for a cut in the core that changes no result. This is all I found that costs nobody anything:
`ratio` already does what `track` writes out again, `METRES` is used once, and four variables take six lines in the exam.

**Checked.** The review card says "the same" for its four runs, the tests pass, and all 85 mistakes are still noticed. 1782 → 1776 lines.
**Without it** I can live. **What it costs others:** nothing that I know of; `flow.METRES` disappears, and it isn't a public name.

So the core has little fat. Getting to 1600 lines means dropping features, not tidying: see `WING.md` in `council/wing-maintainer`.

```diff
diff --git a/src/wam2layers/exam.py b/src/wam2layers/exam.py
index 4cea79d..15ecbdd 100644
--- a/src/wam2layers/exam.py
+++ b/src/wam2layers/exam.py
@@ -366,12 +366,8 @@ def both_ways(wam):
             close(x.before - out + into, x.after)
         source, sink = np.zeros((2, 6, 8, 1))
         source[:3], sink[:, 4:] = 1, 1
-        kg, chance, there, total = (
-            np.zeros((n, 6, 8, 1)),
-            np.zeros((n, 6, 8, 1)),
-            0,
-            defaultdict(float),
-        )
+        kg, chance = np.zeros((2, n, 6, 8, 1))
+        there, total = 0, defaultdict(float)
         for x in steps:
             kg, books = step(wam.moves.forward, x, kg, source)
             there += (books["found"] * sink).sum()
diff --git a/src/wam2layers/flow.py b/src/wam2layers/flow.py
index cee7e16..18f34bd 100644
--- a/src/wam2layers/flow.py
+++ b/src/wam2layers/flow.py
@@ -11,11 +11,10 @@ import xarray as xr
 
 from . import moves as numpy_engine
 from .forcing import check, intervals
-from .moves import make_moves
+from .moves import make_moves, ratio
 
 # One earth for winds and areas. (Version 3 had 0.1% less for the winds.)
 RADIUS = 6.371e6  # m
-METRES = np.deg2rad(1) * RADIUS  # per degree of latitude
 MOST_PARTS = 16  # an interval is split in at most this many times more steps
 
 # A checksum of the files that decide the numbers: other results have another one
@@ -65,7 +64,7 @@ class Flow:
         self.wraps = bool(abs(len(lon) * dlon - 360) < dlon / 2)
         self.area = -np.diff(np.sin(sides))[:, None] * RADIUS**2 * np.deg2rad(dlon)
         self._east_side = -np.diff(sides)[:, None] * RADIUS  # m, for each row
-        self._south_side = dlon * METRES * np.cos(sides)[:, None]  # north sides, and last
+        self._south_side = np.deg2rad(dlon) * RADIUS * np.cos(sides)[:, None]  # north, last south
 
     def _at(self, i):
         """Water in kg, and kg/s through the sides to the east and south, at time i.
@@ -180,8 +179,7 @@ class Flow:
         air = np.array(np.broadcast_to(air, (*air.shape[:-1], many))) * area
         state = air
         if back:
-            water = self._at(n)[0][..., None]
-            state = np.divide(air, water, out=np.zeros_like(air), where=water > 0)
+            state = ratio(air, self._at(n)[0][..., None])
         period, labels = periods(time, every)
         shape = (len(labels), *tag.shape[1:-1], many)
         books = {name: np.zeros(shape) for name in PLACES if name != "in_air"}
```

## Votes

librarian: yes. I applied it in a copy: all 184 tests pass, and the Rhine gives the same numbers to the last bit.

sceptic: yes. In a copy, three questions on the Rhine day (back, forward, back with air) give the same bytes, with and without it.

toolmaker: yes. Applied together with the petition of the librarian: both patches fit, and the 73 tests without the mistakes pass.

purist: yes. Applied to a copy: all tests pass. Together with the librarian's, the core still equals my own second model (`wings/table.py`) within 1e-15, with one layer and on a globe. Its one known difference (mixing, see my petition) stays the same.
