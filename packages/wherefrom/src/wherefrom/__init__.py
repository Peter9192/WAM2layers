"""Follow tagged material through a layered grid, forward or backward in time.

You know how much of something is in every grid cell (the stock) and how much moves between
the cells (the flows). Mark part of what enters, and this package tells where it ends up.
Reverse the flows, mark part of what leaves, and it tells where that came from.
"""

from wherefrom.budget import closed_stock, courant_number, infer_exchange
from wherefrom.flows import Flows, to_faces
from wherefrom.tracing import Step, step, trace

__all__ = [
    "Flows",
    "Step",
    "closed_stock",
    "courant_number",
    "infer_exchange",
    "step",
    "to_faces",
    "trace",
]
