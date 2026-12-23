"""Measure how fast the control room is.

GRAPHICS=wsl-gpu python tests/control_room/benchmark.py <config.yaml>
"""

import json
import sys
from pathlib import Path

import psutil
from browser import open_browser, serve

MEASURE = """
async () => {
  const a = controlRoom, run = a.run, sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const out = { renderer: a.renderer, pixels: [a.canvas.width, a.canvas.height] };
  // Real images per second, while playing with everything switched on
  a.seek(run.steps * 0.3); a.play(1); await sleep(1500);
  const times = [];
  await new Promise((done) => {
    const count = (t) => { times.push(t); t - times[0] < 5000 ? requestAnimationFrame(count) : done(); };
    requestAnimationFrame(count);
  });
  const gaps = times.slice(1).map((t, i) => t - times[i]).sort((x, y) => x - y);
  out.framesPerSecond = 1000 * gaps.length / (times.at(-1) - times[0]);
  out.slowestFrame99 = gaps[Math.floor(gaps.length * 0.99)];
  a.play(0);
  // Time that the graphics card needs for one image, and for one step
  const each = (n, f) => { run.wait(); const t = performance.now(); for (let i = 0; i < n; i++) f(); run.wait(); return (performance.now() - t) / n; };
  out.millisecondsPerImage = each(20, () => a.scene.draw(a.camera, a.view, a.scales, 0));
  // From a click to the result, with the page drawing in between
  const clicks = [];
  for (const place of [[0, a.camera.y], [0.02, a.camera.y], [0.04, a.camera.y]]) {
    const t = performance.now();
    a.chooseRegion(place);
    while (!run.done) await new Promise(requestAnimationFrame);
    clicks.push(performance.now() - t);
  }
  out.clickToResult = clicks;
  // Only the steps, without drawing
  run.restart();
  const t = performance.now();
  run.solve(Infinity); run.wait();
  out.stepsPerSecond = 1000 * run.steps / (performance.now() - t);
  // Jump to a random moment: a kept state and the steps after it
  out.jump = each(20, () => { run.at(Math.floor(Math.random() * run.steps)); run.wait(); });
  return out;
}
"""

config = Path(sys.argv[1])
with (
    serve(config) as (_, url),
    open_browser(viewport={"width": 1440, "height": 860}) as browser,
):
    page = browser.new_page()
    page.goto(f"{url}/?play=0")
    page.wait_for_function("window.controlRoom?.result", timeout=200_000)
    result = {"firstResult": page.evaluate("controlRoom.solveTime")}
    result |= page.evaluate(MEASURE)
    processes = [
        p for p in psutil.Process().children(recursive=True) if "chrome" in p.name()
    ]
    result["browserMegabytes"] = sum(p.memory_info().rss for p in processes) / 1e6
print(json.dumps(result, indent=1))
