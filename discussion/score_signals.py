"""Which signal tells good from wrong runs? Uses the output of when_to_stop.py and of five-packages.

    python discussion/score_signals.py <folder of five-packages>

Wrong: more than 2% misplaced, or created water of more than 0.1% of the tagged water.
"""

import sys
from pathlib import Path

number = lambda text: float(text.strip("%")) if text.endswith("%") else 100 * float(text)  # noqa: E731
runs = []  # case, step, limit, cells, held, created, misplaced (in %)
for line in Path("discussion/when_to_stop.txt").read_text().splitlines()[1:]:
    left, signals, misplaced = line.split("|")
    *case, step, limit = left.split()
    if int(step) >= 240:
        values = [number(x) for x in [*signals.split(), misplaced.strip()]]
        runs.append((" ".join(case), int(step), float(limit), *values))

folder = Path(sys.argv[1]) / "discussion"
held_back = [r.split() for r in (folder / "held_back.txt").read_text().splitlines()[1:]]
scan = [r.split() for r in (folder / "limit_scan.txt").read_text().splitlines() if "as main" in r]
created = {(r[2], float(r[3])): (number(r[6]), number(r[5])) for r in scan if len(r) == 10}
for step, limit, cells, held, _ in held_back:
    values = number(cells), number(held), *created[step, float(limit)]
    runs.append(("Eiffel backward", int(step), float(limit), *values))

for limit in (0.5, 0.8, 1.0):
    some = [r for r in runs if r[2] == limit]
    wrong = [r for r in some if r[6] > 2 or r[5] > 0.1]
    good = [r for r in some if r not in wrong]
    print(f"\nlimit {limit}: {len(wrong)} wrong and {len(good)} good runs")
    rules = {
        "cells > 1%": lambda r: r[3] > 1,
        "cells > 5%": lambda r: r[3] > 5,
        "cells > 10%": lambda r: r[3] > 10,
        "held > 0.5%": lambda r: r[4] > 0.5,
        "held > 1%": lambda r: r[4] > 1,
        "held > 2%": lambda r: r[4] > 2,
        "created > 0.1%": lambda r: r[5] > 0.1,
        "created > 0.001%": lambda r: r[5] > 0.001,
        "held > 1% or created > 0.1%": lambda r: r[4] > 1 or r[5] > 0.1,
    }
    for name, rule in rules.items():
        missed = [r for r in wrong if not rule(r)]
        alarms = [r for r in good if rule(r)]
        worst = max((r[6] for r in missed), default=0)
        print(
            f"  {name:28} missed {len(missed):2} (worst: {worst:4.1f}% misplaced),"
            f" false alarms {len(alarms):2}"
        )
