# Petition of the toolmaker: levels in any order, and an area across the date line

**1. A bug: levels from the ground up stop the reader**, if they aren't pressures. `np.argsort` keeps the level coordinate, and xarray refuses an
index with other labels: `IndexError: dimension coordinate 'level' conflicts`. ERA5 comes from the top down, so nobody saw it. Climate models
such as UKESM come from the ground up. `.values` repairs it.

**2. The date line.** The reader sorts longitudes from -180 to 180. An area from 160 E to 160 W then has a gap, and `Flow` stops. The change puts
the eastern half first, and lets longitudes run on beyond 180. `region` already works with that (it counts modulo 360). A globe stays from -180 to 180.

**Without it** my wing works: it turns the levels around, and has `side_by_side` for the date line. This is for people who read their own files.
**What it costs others:** areas across the date line get longitudes up to 360. That was an error before, so nobody has them. Four lines more in
`atmosphere.py`, which is 284 lines (ceiling 290).

**Checked** in a copy: the 82 tests without the mistakes pass. ERA5 files moved to the date line give the same origins to the last bit, and ERA5 model levels turned upside down give
the same atmosphere. Not checked: the exam's mistakes, and a new test in the core (it should come with it).

```diff
--- a/src/wam2layers/atmosphere.py
+++ b/src/wam2layers/atmosphere.py
@@ -141,3 +141,4 @@
     air = air.transpose("time", "level", "latitude", "longitude")
-    air = air.isel(level=np.argsort(air.p_bottom.mean(("time", "latitude", "longitude"))))
+    order = np.argsort(air.p_bottom.mean(("time", "latitude", "longitude")).values)
+    air = air.isel(level=order)
     thick = (air.p_bottom - air.p_top).clip(0)
@@ -179,3 +180,7 @@
     data = data.assign_coords(longitude=(data.longitude + 180) % 360 - 180)
-    return data.sortby("longitude").sortby("latitude", ascending=False)
+    data = data.sortby("longitude").sortby("latitude", ascending=False)
+    lon = data.longitude.values  # across the date line: let it run on beyond 180
+    gaps = np.diff(lon, append=lon[0] + 360)
+    west = lon <= lon[gaps.argmax()] if gaps.argmax() < len(lon) - 1 else False
+    return data.assign_coords(longitude=lon + 360 * west).sortby("longitude")
```

## Votes

sceptic: 1 yes; 2 no, because as written it also changes globes: a 0.25 degree globe now starts at -180 but then at -179.75, and with rounding (0.1 degrees in float32) at -27.8, so mask files on the old longitudes no longer fit; I would vote yes with `if gaps[:-1].max() > 1.5 * np.median(gaps)` instead of `if gaps.argmax() < len(lon) - 1`, which keeps all globes that I tried and still joins 160 to 200 (mask files on -180 to 180 still don't fit such an area; boxes do).

purist: yes to part 1; no to part 2 as it is, because it rolls globes too: 70 of 72 regular global grids that I tried no longer stay below 180 (1 degree becomes -179 to 180), since all gaps are equal and `argmax` takes the first; with `if gaps.max() > 1.5 * gaps[-1] else False` instead of `if gaps.argmax() < len(lon) - 1 else False` it is 0 of 72, the date line still works, and I vote yes.
