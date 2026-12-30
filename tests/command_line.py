"""Run commands in the tests, as you would on the command line."""

from wam2layers.cli import app


def run(*command) -> None:
    """Run a command, such as run("track", "config.yaml")."""
    words = [str(word) for word in command]
    app.meta(words, exit_on_error=False, result_action="return_value")
