"""From measured numbers to 40 years. Prints the table of REPORT.md.

Everything under MEASURED comes from this computer (tools/measure.py, tools/mirror.py);
everything under ASSUMED does not.
"""

YEARS = 40
DAYS = YEARS * 365.25
TIMES = DAYS * 24  # hourly input

MEASURED = {
    "download, GB per time": 4.727 / 13,
    "download, Mbit/s": 407,
    "two-layer data, MB per time (all bits)": 24.3,
    "two-layer data, MB per time (12 bits)": 13.1,
    "main: two-layer data, s per time (1 process)": 101.7 / 13,
    "here: two-layer data, s per time (4 workers)": 0.40,
    "main: tracking, ms per step": 19.9 / 90 * 1000,
    "here: tracking, ms per step (4 threads)": 17.4,
    "here: extra region, ms per step": (82.8 - 17.4) / 9,
    "output, MB per day per region": 2.7,
}
ASSUMED = {
    "node: runs next to each other, each as fast as this laptop with 4 threads": 10,
    "node: workers for two-layer data, compared with 4 on this laptop": 10,
    "node: download, Mbit/s": 10_000,
    "tail of each period, days": 30,
}


def hours(seconds):
    h = seconds / 3600
    return (
        f"{h / 24:.0f} days"
        if h > 72
        else f"{h:.0f} hours" if h > 2 else f"{h * 60:.0f} min"
    )


def main():
    m, a = list(MEASURED.values()), list(ASSUMED.values())
    for title, values in (("Measured", MEASURED), ("Assumed", ASSUMED)):
        print(f"{title}:")
        for name, value in values.items():
            print(f"  {name}: {value:.3g}")
    terabyte = TIMES * m[0] / 1000
    download = lambda speed: hours(terabyte * 8e6 / speed)  # noqa: E731
    print(f"\n{TIMES:.0f} times, {terabyte:.0f} TB to download")
    print(
        f"two-layer data: {TIMES * m[2] / 1e6:.1f} TB, with 12 bits {TIMES * m[3] / 1e6:.1f} TB"
    )
    print(f"output: {DAYS * m[9] / 1000:.0f} GB per region")
    rows = [("download", download(m[1]), download(m[1]), download(a[2]))]
    rows.append(
        (
            "two-layer data",
            hours(TIMES * m[4]),
            hours(TIMES * m[5]),
            hours(TIMES * m[5] / a[1]),
        )
    )
    year = 1 + a[3] / 365.25  # periods of a year
    for step in (480, 240):
        n = DAYS * 86400 / step
        for regions in (1, 10):
            here = n * (m[7] + (regions - 1) * m[8]) / 1000
            rows.append(
                (
                    f"tracking, {regions} region(s), {step} s",
                    hours(n * m[6] / 1000 * regions),
                    hours(here),
                    hours(here * year / a[0]),
                )
            )
    print(f"\n{'':34}{'main':>12}{'laptop':>12}{'one node':>12}")
    for name, *values in rows:
        print(f"{name:34}" + "".join(f"{v:>12}" for v in values))
    print(f"\nperiods of a year with their tail: {year - 1:.0%} more steps")


if __name__ == "__main__":
    main()
