"""Command line: python -m linearwam preprocess|track <config> [options]."""

import argparse
import json
import time

import jax

from linearwam import io, preprocess, run


def main():
    parser = argparse.ArgumentParser(prog="linearwam", description=__doc__)
    parser.add_argument("task", choices=["preprocess", "track"])
    parser.add_argument("config", help="a config file of WAM2layers")
    parser.add_argument("--method", choices=["linear", "main"], default="linear")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="change options of the config file")
    args = parser.parse_args()

    start = time.perf_counter()
    config = io.Config.from_yaml(args.config, **dict(x.split("=", 1) for x in args.set))
    if args.task == "preprocess":
        preprocess.preprocess(config)
    else:
        result = run.run(config, args.method)
        print("Seconds:", {k: round(v, 2) for k, v in result["timing"].items()})
        if "appear" in result["totals"]:
            parts = {k: round(float(v[0]), 4) for k, v in run.budget(result).items()}
            print("Sources of the tagged rain:", json.dumps(parts | {"sum": sum(parts.values())}))
    print(f"Ready in {time.perf_counter() - start:.1f} s on {jax.devices()[0]}")


if __name__ == "__main__":
    main()
