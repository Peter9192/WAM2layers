"""Eiffel with other time steps, with and without the corrected vertical flux.

GRAPHICS=wsl-gpu python discussion/timestep.py <config-eiffel.yaml>

Does the shader agree with the table of right-answer, and does each repair on its own help?
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "tests/control_room"))
from browser import open_browser, serve  # noqa: E402

RUN = """async () => {
  const { Run } = await import("/js/model.js");
  const a = controlRoom, rows = [];
  for (const correctFz of [false, true])
    for (const timestep of [1200, 600, 480, 240, 120, 60]) {
      const run = new Run(a.gl, a.input, a.originalRegion, { timestep, correctFz });
      run.solve(Infinity);
      const v = run.read(run.at(run.steps)), n = a.land.length, end = run.balance.at(-1);
      let land = 0;
      for (let c = 0; c < n; c++) land += v[4 * (n + c)] * a.land[c] * a.meta.area[Math.floor(c / a.meta.nlon)] / 1e12;
      rows.push([correctFz, timestep, ...[end.found, land, end.lost].map((x) => 100 * x / end.tagged)]);
      run.dispose();
    }
  return rows;
}"""

with serve(sys.argv[1]) as (_, url), open_browser() as browser:
    page = browser.new_page()
    page.goto(url + "/?play=0")
    page.wait_for_function("window.controlRoom?.result", timeout=200_000)
    print("vertical flux  time step   found  from land  over the edge  (% of the rain)")
    for fixed, step, found, land, lost in page.evaluate(RUN):
        print(f"{'corrected' if fixed else 'as main':13} {step:7} s {found:9.1f} {land:9.1f} {lost:12.1f}")
