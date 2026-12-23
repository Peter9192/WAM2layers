"""Commands: python -m wam2layers.scale --help"""

import time
from pathlib import Path

import click

from wam2layers.scale import clock


@click.group()
def cli():
    """WAM2layers for decades, the globe and ensembles."""


config = click.argument("config_file", type=click.Path(exists=True))
workers = click.option("--workers", default=2, show_default=True, help="Processes.")


@cli.command()
@config
@workers
@click.option("--yes", is_flag=True, help="Don't ask before a large download.")
def prepare(config_file, workers, yes):
    """Make two-layer data. Run it again to continue."""
    from wam2layers.scale.settings import Settings
    from wam2layers.scale.sources import ARCO

    settings = Settings(config_file)
    c = settings.config
    if settings.source[1][0] == ARCO:
        first, last = map(
            clock.from_cftime, (c.preprocess_start_date, c.preprocess_end_date)
        )
        n = (last - first) // clock.length(c.input_frequency) + 1
        click.echo(
            f"This downloads about {n * 0.37:.1f} GB ({n} times, always the whole "
            f"globe), needs about {workers * 1.6:.1f} GB of memory and stores about "
            f"{n * 0.024:.1f} GB (minus what was done before)."
        )
        if not yes:
            click.confirm("Continue?", abort=True)
    settings.prepare(workers)


@cli.command()
@config
@click.option("--threads", type=int, help="Default: 1 for a region, 4 for a large grid")
@click.option("--period", help="Split in periods of this length, e.g. 30D")
@click.option(
    "--tail", default="30D", show_default=True, help="Follow each period after"
)
@workers
@click.option("--like-main", is_flag=True, help="Repeat known bugs, to compare")
@click.option("--netcdf", is_flag=True, help="Also write the netCDF files of main")
def track(config_file, threads, period, tail, workers, like_main, netcdf):
    """Track moisture. Run it again to continue."""
    from wam2layers.scale import export, periods
    from wam2layers.scale.settings import Settings
    from wam2layers.scale.track import track

    settings = Settings(config_file)
    store = settings.store()
    run = settings.run(store, like_main)
    if period:
        if settings.config.tracking_domain is not None:
            raise click.ClickException(
                "--period doesn't work with a tracking_domain yet"
            )
        results, leftover = periods.track_periods(
            settings.store_path, run, settings.folder,
            clock.length(period), clock.length(tail), workers, threads or 1,
        )  # fmt: skip
        click.echo(f"Largest leftover in one cell: {leftover.max():.3g} kg/m2")
    else:
        results = track(store, run, settings.folder, threads=threads)
    if netcdf:
        for i, tracer in enumerate(run.tracers):
            export.to_netcdf(results, settings.folder / "netcdf" / tracer.name, i)


@cli.command()
@config
def check(config_file):
    """Read all files, and report what is missing or damaged."""
    from wam2layers.scale.settings import Settings
    from wam2layers.scale.store import MissingData
    from wam2layers.scale.track import Results

    settings = Settings(config_file)
    problems = []
    store = settings.store()
    for index in range(store.n):
        try:
            store.read(index)
        except MissingData as error:
            problems.append(str(error))
    for path in sorted(settings.folder.glob("**/results.zarr")):
        problems += [f"{path.parent}: {p}" for p in Results(path.parent).problems()]
    click.echo("\n".join(problems) or "Everything is there, and nothing is damaged.")
    if problems:
        raise SystemExit(1)


@cli.command()
@click.option("--folder", default="runs/demo", show_default=True, type=Path)
def demo(folder):
    """Made-up weather, a run that is killed several times, and one run in parts."""
    from wam2layers.scale.demo import main

    start = time.time()
    main(folder)
    click.echo(f"\nThe demo took {time.time() - start:.0f} s.")


if __name__ == "__main__":
    cli()
