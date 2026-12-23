"""wam2layers download: example cases, with atmosphere data and a config."""

import logging

import click

from wam2layers import atmosphere

# Example datasets that are available for automatic downloading
AVAILABLE_CASES: dict[str, str] = {
    "example-input-volta": "10.4121/bbe10a2a-39dc-4098-a69f-0f677d06ecdd.v2",
    "example-input-eiffel": "10.4121/f9572240-f179-4338-9e1b-82c5598529e2.v1",
}


# Command line setup for downloading input data
@click.command()
@click.pass_context
@click.argument("case", type=click.Choice(AVAILABLE_CASES.keys()))
def download(ctx, case):
    """Download input data for named (example) cases."""
    logging.basicConfig(level=logging.INFO)
    doi = AVAILABLE_CASES.get(case, None)

    if doi is None:
        raise ValueError(
            f"Cannot download input data for {case}. Choose from {AVAILABLE_CASES.keys()}"
        )

    atmosphere.download(doi, case)
