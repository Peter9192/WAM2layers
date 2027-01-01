"""How much memory we use. Too much is the most common reason that a run stops."""

import logging
import sys

logger = logging.getLogger(__name__)


def log_peak_memory() -> None:
    """Log the most memory that this process has used so far. Windows doesn't tell."""
    if sys.platform == "win32":
        return
    import resource  # only exists on Linux and macOS

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gigabytes = peak / 1e9 if sys.platform == "darwin" else peak / 1e6  # bytes, or kB
    logger.info(f"Most memory used so far: {gigabytes:.1f} GB")
