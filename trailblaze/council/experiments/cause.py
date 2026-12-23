"""Why does backward tracking find more than forward? Change one thing at a time in pairs.py, at 1 degree.

net:  what stays in a cell during a backward step is the water at the end, minus what flowed in, minus what appeared
      from nowhere. In pairs.py, as in WAM2layers 3, water that appeared counts as water that was there already, so it
      keeps its tag going back; in forward tracking it has no tag.
same: rain is divided over the layers, and the wind limited, in the same way in both directions.
Both: the backward step is the exact transpose of the forward one. Then the tables should be equal.
"""
import sys
from pathlib import Path

import numpy as np

text = Path("pairs.py").read_text().split('if __name__ == "__main__":')[0]


def change(text, old, new, times=1):
    assert text.count(old) == times, (old, text.count(old))
    return text.replace(old, new)


SAME = [("limit * s * area", "limit * np.minimum(s0, s1) * area", 2),
        ("rain = precip * s / s.sum(0)", "rain = precip * s_mean / s_mean.sum(0)", 1)]
NET = [("    sink, source = rain, evaporation\n",
        "    rest = s1 - s0 - inflow - evaporation + rain - np.stack([-fz, fz])\n    sink, source = rain, evaporation\n", 1),
       ("1 - out / mass", "1 - (out + backward * rest * area) / mass", 1)]
CASES = {"as it is": [], "net": NET, "same": SAME, "net and same": NET + SAME}
folder, limit = "../_shared/reference-eiffel/preprocessed_data", float(sys.argv[1])  # part of the water that wind may take in a step
out = Path("out/cause"); out.mkdir(exist_ok=True)
for name, changes in CASES.items():
    code = text
    for c in changes:
        code = change(code, *c)
    m = {"__name__": "cause_" + name.replace(" ", "_")}
    exec(compile(change(code, ", cache=True", ""), "pairs.py", "exec"), m)
    lat, lon, data = m["load"](folder, 4, 14)
    T = {}
    for d in ("forward", "backward"):
        f = out / f"{d}.f4"; f.unlink(missing_ok=True)
        m["print"] = lambda *a, **k: None
        m["run"](lat, lon, data, 480, limit, d, 2432 // 64 * 64, f, 1000)
        n = lat.size * lon.size
        T[d] = np.fromfile(f, "f4").reshape(n, n).astype("f8"); f.unlink()
    F, B = T["forward"], T["backward"].T
    print(f"limit {limit}, {name:13}: forward {F.sum():.4e} kg, backward/forward {100 * (B.sum() / F.sum() - 1):+.3f}%, "
          f"with another pair {50 * abs(F / F.sum() - B / B.sum()).sum():.3f}%", flush=True)
