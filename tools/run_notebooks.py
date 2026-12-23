"""Run the notebooks and keep the output in them: python tools/run_notebooks.py [names]

Notebook 1 downloads data (1 to 3 minutes). Notebook 3 does its last part only if the
environment variable EIFFEL has the folder with the ERA5 files of that case.
"""

import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

folder = Path(__file__).parents[1] / "notebooks"
for path in sorted(folder.glob("*.ipynb")):
    if sys.argv[1:] and not any(name in path.name for name in sys.argv[1:]):
        continue
    start = time.time()
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(
        notebook,
        timeout=1200,
        coalesce_streams=True,
        kernel_name="python3",
        resources={"metadata": {"path": folder}},
    ).execute()
    for cell in notebook.cells:
        cell.metadata.pop("execution", None)  # times, which change with every run
    nbformat.write(notebook, path)
    print(f"{path.name}: {time.time() - start:.0f} s, {path.stat().st_size / 1000:.0f} kB")
