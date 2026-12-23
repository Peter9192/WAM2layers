"""How wrong is WAM2layers, and why?

    python -m wam2layers.numerics                      demo: known answers and the small test case
    python -m wam2layers.numerics eiffel <folder>      error budget for Eiffel (about 15 minutes)

<folder> has a config with preprocessed data, like the Eiffel example.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("NUMBA_NUM_THREADS", "4")  # more is slower on grids of this size

from wam2layers.numerics import balance, budget, exact, figures
from wam2layers.numerics.case import load_case
from wam2layers.numerics.main_scheme import track_main
from wam2layers.numerics.measures import land_mask, misplaced, summary
from wam2layers.numerics.more_layers import BOUNDARIES, with_layers
from wam2layers.numerics.scheme import track

MODELS = {
    "main": lambda case, m0: track_main(case, m0=m0),
    "main, balance corrected": lambda case, m0: track_main(case, m0=m0, bug_area=False),
    "better scheme, donor cell": lambda case, m0: track(case, m0=m0, order=1),
    "better scheme, third order": lambda case, m0: track(case, m0=m0),
}
CASES = {
    "Wind at all angles": (exact.tilted_rotation, (2.0, 1.0, 0.5)),
    "Shear, exchange, rain and evaporation": (exact.sheared_column, (1.0, 0.5, 0.25)),
}


def known_answers(folder):
    tables = {}
    for title, (make, spacings) in CASES.items():
        print(f"\n{title}: error in tagged water [% of the total], and order of convergence")
        print(f"{'grid spacing [degrees]':28}" + "".join(f"{d:9g}" for d in spacings))
        errors = {name: [] for name in MODELS}
        for name, model in MODELS.items():
            for d in spacings:
                case, m0, right = make(d=d, timestep=2400.0 * d)
                errors[name].append(exact.error(model(case, m0)["m"] / case.s[0], right, case))
            order = np.log2(errors[name][-2] / errors[name][-1])
            values = "".join(f"{100 * e:9.3f}" for e in errors[name])
            print(f"{name:28}{values}   order {order:.1f}")
        tables[title] = (spacings, errors)
    figures.convergence(tables, folder / "convergence.png")


# Source of error: (label, kind, with the error, without it)
NUMERICS, OPEN, INPUT = "numerics of main", "not known from the input", "resolution of the input"
SOURCES = [
    ("donor cell: numerical diffusion", NUMERICS, "best: donor cell", "best"),
    ("wind limit", NUMERICS, "main: short step, limits as before", "main: short step, no wind limit"),
    ("E and P missing in vertical flux", NUMERICS, "main", "main: balance corrected"),
    ("rain and evaporation half an hour late", NUMERICS, "main", "main: rain at its own time"),
    ("time step of 480 s", NUMERICS, "main", "main: short step, limits as before"),
    ("length of a degree", NUMERICS, "main", "main: exact geometry"),
    ("clipping", NUMERICS, "main", "main: no clipping"),
    ("limit on vertical flux", NUMERICS, "main", "main: no limit on Fv"),
    ("vertical mixing: kvf 0 instead of 3", OPEN, "best: kvf 0", "best"),
    ("vertical mixing: kvf 1", OPEN, "best: kvf 1", "best"),
    ("vertical mixing: kvf 10", OPEN, "best: kvf 10", "best"),
    ("8 layers, kvf 3", OPEN, "layers 8: kvf 3", "best"),
    ("8 layers, other mixing (see report)", OPEN, "layers 8: kvf 0, all mixed in 24h", "best"),
    ("residual: no tagged water", OPEN, "best: residual untagged", "best"),
    ("rain only from the upper layer", OPEN, "best: rain from upper", "best"),
    ("rain only from the lower layer", OPEN, "best: rain from lower", "best"),
    ("input every 3 hours", INPUT, "best: input 3h", "best"),
    ("input every 6 hours", INPUT, "best: input 6h", "best"),
    ("input on 0.5 degree", INPUT, "best: input 0.5 deg", "best"),
    ("input on 1 degree", INPUT, "best: input 1 deg", "best"),
]


def sources_of_error(case, results):
    """For each source of error: what it changes, with everything else the same."""
    rows = []
    print("\nOne change at a time" + f"{'misplaced %':>40}{'on land':>9}{'found':>9}{'km':>7}")
    for label, kind, name, other in SOURCES:
        if name not in results:  # optional
            continue
        a, b = results[name], results[other]
        here = case
        cells = case.tag.shape[0] // a["track"].shape[0]
        track_b = b["track"]
        if cells > 1:
            here = budget.coarser_input(case, cells=cells)
            track_b = budget.coarser_input(case.but(precip=track_b[None]), cells=cells).precip[0]
        x, y = summary(here, a), summary(case, b)
        moved = misplaced(here, a["track"], track_b)
        rows.append((label, kind, moved, x["land"] - y["land"]))
        print(
            f"{label:42}{moved:18.2f}{x['land'] - y['land']:+9.2f}{x['found'] - y['found']:+9.2f}"
            f"{x['distance'] - y['distance']:+7.0f}"
        )
    return rows


def print_table(case, results, reference):
    """One row per experiment, all with the same measures."""
    print(
        f"{'':38}{'source':>8}{'on land':>8}{'distance':>9}{'edge':>7}{'still':>7}{'not':>7}{'misplaced':>11}\n"
        f"{'':38}{'found %':>8}{'%':>8}{'km':>9}{'%':>7}{'in air':>7}{'closed':>7}{'%':>11}"
    )
    for name, result in results.items():
        if result["track"].shape != case.tag.shape:
            cells = case.tag.shape[0] // result["track"].shape[0]
            here = budget.coarser_input(case, cells=cells)
            fine = results[reference]["track"][None]
            other = budget.coarser_input(case.but(precip=fine), cells=cells).precip[0]
        else:
            here, other = case, results[reference]["track"]
        row = summary(here, result)
        land = "" if np.isnan(row["land"]) else f"{row['land']:.2f}"
        print(
            f"{name:38}{row['found']:8.2f}{land:>8}{row['distance']:9.0f}{row['edge']:7.2f}"
            f"{row['left']:7.2f}{row.get('residual', row.get('clipped')):7.2f}"
            f"{misplaced(here, result['track'], other):11.2f}"
        )


def print_balance(case):
    print("\nWater balance of the input: root mean square in mm/day, for averages over blocks")
    names = ["storage", "divergence", "evap", "precip", "residual"]
    print("  hours cells" + "".join(f"{n:>12}" for n in names))
    blocks = [b for b in ((1, 1), (6, 1), (24, 1), (24, 8), (24, 40)) if b[0] < len(case.s)]
    for row in balance.table(case, blocks):
        print(f"{row['hours']:7}{row['cells']:6}" + "".join(f"{row[n]:12.2f}" for n in names))


def small_case(folder, processes):
    root = Path(__file__).parents[3]
    case = load_case(
        root / "tests/test_data/config_rhine.yaml",
        root=root,
        data=root / "tests/test_data/verify_output/preprocessed_data",
    ).but(end=18 * 3600.0, tag_start=6 * 3600.0)
    print("\nSmall test case (Rhine, 12 hours of rain, tracked back over 18 hours)")
    print_balance(case)
    results = budget.run_all(case, folder / "rhine", budget.experiments(case.timestep), processes)
    print("\nMost water is still in the air: 18 hours is too short for a real error budget.")
    print("Misplaced: compared with the better scheme.\n")
    print_table(case, results, "best")
    fields = {"main": results["main"], "better scheme": results["best"], "parcels": results["parcels"]}
    figures.maps(
        case, {k: r["track"] for k, r in fields.items()}, folder / "rhine.png",
        ("better minus main", "better scheme", "main"),
    )  # fmt: skip


def eiffel(args):
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    case = load_case(Path(args.folder) / args.config)
    runs = budget.experiments(case.timestep)
    if args.refine:
        runs |= budget.refinements()
    results = budget.run_all(case, folder / "eiffel", runs, args.processes)
    if args.layers:
        days = pd.date_range(args.first_day, periods=int(np.ceil(len(case.s) / 24)))
        for n in (1, 4, 8):
            print(f"Reading raw data for {n} layers")
            other = with_layers(case, args.folder, BOUNDARIES[n], [f"{d:%Y-%m-%d}" for d in days])
            # each process counts about 0.25 GB per layer
            runs = budget.layer_experiments(n)
            results |= budget.run_all(other, folder / "eiffel", runs, 3 if n == 8 else 2)
    print_balance(case)
    print()
    print_table(case, results, "best")
    figures.bars(sources_of_error(case, results), folder / "budget.png")
    figures.maps(
        case,
        {
            "main": results["main"]["track"],
            "better scheme": results["best"]["track"],
            "parcels": results["parcels"]["track"],
        },
        folder / "eiffel.png",
        ("better scheme minus main", "better scheme", "main"),
        land=land_mask(case),
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", nargs="?", choices=["demo", "eiffel"], default="demo")
    parser.add_argument("folder", nargs="?", help="folder with the config (eiffel)")
    parser.add_argument("--config", default="config-eiffel.yaml")
    parser.add_argument("--output", default="my_output", help="results of runs are kept here")
    parser.add_argument("--processes", type=int, default=4, help="about 0.8 GB each for Eiffel")
    parser.add_argument("--layers", action="store_true", help="also other numbers of layers")
    parser.add_argument("--first-day", default="2021-07-01", help="of the raw data, for --layers")
    parser.add_argument("--refine", action="store_true", help="also finer grids: slow")
    args = parser.parse_args()
    if args.what == "eiffel":
        if not args.folder:
            parser.error("eiffel needs the folder with the config")
        return eiffel(args)
    start = time.time()
    folder = Path(args.output) / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    small_case(folder, args.processes)  # first: it starts processes, and numba threads don't like that
    known_answers(folder)
    print(f"\nFigures are in {folder.absolute()}. Done in {time.time() - start:.0f} s.")


if __name__ == "__main__":
    main()
