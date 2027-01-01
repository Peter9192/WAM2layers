"""So that the tests can import the scripts next to an example."""

import sys
from pathlib import Path

EXAMPLES = Path(__file__).parents[1]
sys.path += [str(EXAMPLES / "july-2021"), str(EXAMPLES / "climate-models")]
