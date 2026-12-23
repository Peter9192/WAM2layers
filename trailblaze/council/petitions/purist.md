# Petition of the purist: draughts mix, they don't swap whole layers

**What is wrong.** The comment in `make_moves` says that mixing "can't do more than mix completely". The code allows more: two layers may swap *all* water of the
smaller one. Completely mixed means that both have the same tagged part. For free water a and b that takes a swap of a * b / (a + b), at most half as much for equal layers.
I found this by writing the model again (`wings/table.py`): it was the only difference.

**Example.** Two layers of 10 kg, a tag only in the upper one, very strong mixing, one step. The core puts the tag for 90% in the lower layer. Mixed is 57% here (the
layers become 11 and 9 kg, and 1 kg sinks). If the air then moves up again, most of the tag swaps back: 90%, 25%, 72%, 38% in the lower layer after 1 to 4 steps.

**What it changes** (Rhine, ERA5 of 2022-08-31, misplaced water):

| | mixing 3 | 10 | 30 | 100 |
|---|---|---|---|---|
| 2 layers | 0.0000% | 0.012% | 0.097% | 0.32% |
| 8 layers | 0.0001% | 0.026% | | |

So no published number moves. It matters for the ranges of the sceptic (mixing 0 to 10, a little), and for anybody who writes a strong mixing rule.
**Without it** my comparison must repair a copy of the core first (`REPAIR` in `second_opinion.py`).
**What it costs others:** 2 lines in `moves.py` (224 of 230) and 1 in `exam.py` (535 of 540). `code` in the outputs changes once. A copy of the step
in another wing (numba, a page) must follow only if it makes the moves itself.

**Checked** in a copy of the skeleton: all 160 tests pass, with one new mistake that the exam notices. The core then equals the table within 1e-12 in all my cases. The exam's old
answer for `leftover` had the same mistake, so it changes too.

```diff
diff --git a/src/wam2layers/exam.py b/src/wam2layers/exam.py
index 4cea79d..5daca9f 100644
--- a/src/wam2layers/exam.py
+++ b/src/wam2layers/exam.py
@@ -59,7 +59,8 @@ MISTAKES = [Mistake(*line) for line in [
     ('rest of a column left where it is', 'moves', 'need -= mean * ratio(need.sum(0), mean.sum(0))', 'need -= 0 * mean'),
     ('rest of a column spread evenly', 'moves', 'need -= mean * ratio(need.sum(0), mean.sum(0))', 'need -= need.mean(0)'),
     ('no mixing', 'moves', 'else mixing * abs(net)', 'else 0 * net'),
-    ('no limit on mixing', 'moves', 'swap = np.minimum(swap, room - abs(net))', 'swap = swap * 1'),
+    ('no limit on mixing', 'moves', 'swap = np.minimum(swap, np.minimum(mixed, room - abs(net)))', 'swap = swap * 1'),
+    ('draughts swap whole layers', 'moves', 'np.minimum(mixed, room - abs(net))', 'room - abs(net)'),
     ('middle layers mix twice', 'moves', 'room[1:-1] /= 2', 'room[1:-1] /= 1'),
     ('unexplained hidden', 'moves', 'appeared=np.maximum(rest, 0),', 'appeared=0 * rest,'),
     ('vanished water takes its tag', 'moves', 'carry(moves, ratio(kg, moves.kept[..., None]), tag)', 'carry(moves, ratio(kg, moves.before[..., None]), tag)'),
@@ -247,10 +248,10 @@ def leftover(wam):
     refused(still, wam, [0], [0], rain=1)
     refused(still, wam, [1, 10], [1, 1], rain=4)  # 2 kg from each layer
     refused(still, wam, [10, 10], [1, 10], evaporation=2)
-    # Mixing at most empties a layer; the one in the middle gives half to each side.
+    # At most completely mixed: a * b / (a + b). The layer in the middle gives half to each side.
     moves = still(wam, [10, 10, 10], [10, 10, 10], rain=1, evaporation=1, mixing=1000)
-    _, up, swap = (moves.between[n][1] for n in ("wind east-west", "exchange", "mixing"))
-    close((up + swap).ravel(), [(10 - 1 / 3) / 2, (10 - 1 / 3) / 2, 0])
+    half = (10 - 1 / 3) / 2  # below it 9 is free: 10 - 1 of evaporation; above it 2 * half
+    close(moves.between["mixing"][1].ravel(), [9 * half / (9 + half), 2 * half / 3, 0])
 
 
 def leak(wam):
diff --git a/src/wam2layers/moves.py b/src/wam2layers/moves.py
index 7d87931..9771538 100644
--- a/src/wam2layers/moves.py
+++ b/src/wam2layers/moves.py
@@ -147,11 +147,13 @@ def make_moves(before, after, east, south, rain, evaporation, mixing=3, seconds=
     # middle has two neighbours, so each gets half; otherwise thin layers go negative.
     room = np.maximum(np.minimum(give - out, take - into), 0)
     room[1:-1] /= 2
-    room = np.minimum(room, np.roll(room, -1, 0))
+    above = np.roll(room, -1, 0)
+    mixed = room * ratio(above, room + above)  # then both have the same tagged part
+    room = np.minimum(room, above)
     room[-1] = 0
     net = np.clip(net, -room, room)
     swap = mixing(mean, net, seconds) if callable(mixing) else mixing * abs(net)
-    swap = np.minimum(swap, room - abs(net))  # it can't do more than mix completely
+    swap = np.minimum(swap, np.minimum(mixed, room - abs(net)))
     up, down = np.maximum(-net, 0), np.maximum(net, 0)
 
     between = winds | {"exchange": (UP, up, down), "mixing": (UP, swap, swap)}
```

## Votes

toolmaker: yes. A swap of a * b / (a + b) indeed gives both layers the same tagged part (worked out by hand), and it is the same backward. Applied in a copy: 95 tests pass, two of the exam's mistakes among them. On my storm (12 days, ERA5 at 1.5 degrees) nothing changes with mixing 3, and 0.01% with 100.

sceptic: yes. My upper end is mixing 1,000,000, far beyond the table above. There, on the Rhine day (2 layers), 0.4% of the map is misplaced, "found" stays 6.6%, and "edge" goes from 3.55 to 3.61%. The gap between no and complete mixing goes from 17.1 to 16.7% of the map. All 177 tests of my branch pass with the change.
