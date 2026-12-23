"""The example of the Eifel flood in one command: `uv run wam2layers`."""

import matplotlib


def main():
    matplotlib.use("agg")  # also works without a screen
    import wam2layers as wam

    print("Following the rain of the Eifel flood, 13 and 14 July 2021, back to its sources ...")
    result = wam.track(
        wam.example("eiffel"), region=[4, 49, 9, 52], event=("2021-07-13", "2021-07-14")
    )
    fig = wam.plot_map(result)
    wam.savefig(fig, "eifel.png", result)
    print("\n" + wam.sentence(result))
    print("\n" + wam.budget(result).to_string())
    print("\nThe map is in eifel.png. It remembers its settings: wam2layers.settings('eifel.png').")
    print("Next: open notebooks/1_flood_event.ipynb, or read README.md.")


if __name__ == "__main__":
    main()
