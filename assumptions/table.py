"""Show the results of an experiment, compared with one of its variants.

uv run assumptions/table.py eifel mixing "kvf 3"

elsewhere: which part of the water that we found is in another place than in that variant [%]
area: how many 1000 km² the main sources cover: the fewest cells with half of the water
"""

import sys

import numpy as np
import pandas as pd
from common import RESULTS, TABLE, elsewhere, read_found

from wam2layers.utils.grid import get_cell_sizes


def half_area(case, experiment, name):
    """Return the area of the fewest cells that have half of the water together [1000 km²]."""
    found = read_found(case, experiment, name).squeeze()
    area = get_cell_sizes(found)[0] * np.ones(found.shape)
    order = np.argsort(-(found.values / area).flatten())
    until = np.cumsum(found.values.flatten()[order]) <= found.values.sum() / 2
    return area.flatten()[order][until].sum() / 1e9


def compare(case, experiment, reference, of=None):
    """Return the lines of results.csv for an experiment, with elsewhere and area.

    of: the experiment with the reference, if that is another one
    """
    table = pd.read_csv(TABLE).query("case == @case and experiment == @experiment")
    table = table.drop_duplicates("variant", keep="last").set_index("variant")
    expected = read_found(case, of or experiment, reference).values
    for name in table.index:
        found = read_found(case, experiment, name)
        if found.shape == expected.shape:
            table.loc[name, "elsewhere"] = elsewhere(found.values, expected)
        table.loc[name, "area"] = half_area(case, experiment, name)
    return table.drop(columns=["case", "experiment", "settings", "src"])


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(compare(*sys.argv[1:]).round(2).to_string())
    print(RESULTS)
