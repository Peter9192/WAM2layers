"""Is the margin for the smearing by the grid large enough? Tested on made-up storms.

    python scripts/doubt_storms.py [seed] [number of storms]        # 60 storms: 2 min

Each storm has its own winds (they turn and grow with height), water, rain and mixing. The
truth is calculated without a grid. The range covers mixing 0 to 10, plus a number of times
the change with half cells. How often does it contain the truth?
"""

import sys

import numpy as np

from wam2layers.wings import doubt

MARGINS = 0, 1, 2, 3, 4


def fixed(value):
    return doubt.Assume(value, (value, value), "not what we test here")


ASSUMED = doubt.Assumptions(
    mixing=doubt.Assume(3, (0, 10), "the storms have a mixing in between"),
    layers=fixed(2),
    longest_step=fixed(600),
    unexplained=fixed("net"),
    cells=doubt.Assume(1, (1, 2), "what we test here"),
)


def random_storm(random):
    west, south, size = (
        random.uniform(4, 10),
        random.uniform(-3, 1),
        random.uniform(1.5, 5),
    )
    return doubt.storm(
        mixing=random.uniform(0, 10),
        low=(random.uniform(3, 9), random.uniform(-6, 6)),
        high=(random.uniform(6, 18), random.uniform(-6, 6)),
        water=(random.uniform(8, 25), random.uniform(5, 15)),
        rain=random.uniform(5, 40) / 86400,
        box=(west, south, west + size, south + size),
    )


def main(seed=1, number=20):
    random, found = np.random.default_rng(seed), []
    for _ in range(number):
        storm = random_storm(random)
        if storm.truth < 0.005:  # the wind misses the box
            continue
        answer = doubt.ask(storm.forcing, rain=storm.rain, assume=ASSUMED)
        ranges = []
        for margin in MARGINS:
            doubt.MARGIN = margin
            ranges.append(answer.share(storm.box))
        found.append([(a.low <= storm.truth <= a.high, a.high - a.low) for a in ranges])
    for margin, result in zip(MARGINS, np.array(found, float).swapaxes(0, 1)):
        contains, width = result.mean(0)
        print(
            f"margin {margin}: contains the truth in {contains:.0%} of {len(found)} storms, "
            f"mean width {width:.4f}"
        )


if __name__ == "__main__":
    main(*(int(x) for x in sys.argv[1:]))
