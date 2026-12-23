# Petition of the librarian: two holes in what the core writes down

**1. A mixing function can still hide a value.** `written_down` refuses numbers from outside the function, but not arrays. With
`F = np.array([3.0])` around `return F * abs(net)`, I changed F to 0: both outputs have exactly the same attributes, and 7.2% of the water is
misplaced (Rhine, stored day). The change refuses everything from outside, except modules such as numpy. So helper functions are refused too.

**2. The checksum of the code leaves out the recipes.** Somebody who changes a sign in `recipes/era5.py` gets other results with the same `code`.

**Checked** in a copy: all tests pass, the array is refused. No results change, no lines are added.
**Without it** my wing works: it refuses the array itself, and counts the recipes. This is for people who use the core alone.
**What it costs others:** a mixing with a helper function must have it inside. The value of `code` changes once.

Not asked: outputs of the core don't say which files they read. Two regions give the same attributes, though `tagged` shows the difference.

```diff
--- a/src/wam2layers/flow.py
+++ b/src/wam2layers/flow.py
@@ -20,8 +20,8 @@
 
 # A checksum of the files that decide the numbers: other results have another one
 CODE = hashlib.sha256()
-for name in ("moves", "flow", "forcing", "atmosphere"):
-    CODE.update(Path(__file__).with_name(f"{name}.py").read_bytes())
+for name in ("moves", "flow", "forcing", "atmosphere", "recipes/era5", "recipes/cmip6"):
+    CODE.update((Path(__file__).parent / f"{name}.py").read_bytes())
 CODE = CODE.hexdigest()[:12]
 
 PLACES = {  # name: what it means backward; what it means forward
@@ -288,8 +288,8 @@
         return str(float(mixing))
     if not inspect.isfunction(mixing) or mixing.__closure__ or mixing.__defaults__:
         raise ValueError("The mixing hides values: write the numbers in the function")
-    names = mixing.__code__.co_names
-    hidden = [n for n in names if isinstance(mixing.__globals__.get(n), (int, float))]
+    around = {n: mixing.__globals__.get(n) for n in mixing.__code__.co_names}
+    hidden = [n for n, x in around.items() if not (x is None or inspect.ismodule(x))]
     if hidden:
         raise ValueError(f"The mixing hides {hidden}: write the numbers in the function")
     return inspect.getsource(mixing)
```

## Votes

sceptic: yes. In a copy the hidden array is refused, and three questions on the Rhine day (back, forward, back with air) give the same bytes. It changes `code`, so results kept under the old one no longer match: apply it together with the maintainer's.

toolmaker: yes. Applied together with the petition of the maintainer: 73 tests pass (without the mistakes). A recipe of a user or a wing still isn't in `code`; that is fine, if WING.md of the library says so.

purist: yes. Applied to a copy together with the maintainer's: all tests pass, and the core still equals my second model within 1e-15, with one layer and on a globe. Its one known difference (mixing, see my petition) stays the same. One hole stays, as I read the code: a number inside an imported module (`mine.F`) is still allowed, because modules are.
