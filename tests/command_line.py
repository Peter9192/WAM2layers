"""Run commands in the tests, as you would on the command line."""

from wam2layers.cli import cli


def run(*command) -> None:
    """Run a command, such as run("track", "config.yaml")."""
    cli.main([str(word) for word in command], standalone_mode=False)
