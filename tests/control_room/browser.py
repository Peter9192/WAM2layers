"""Run the control room in a headless browser."""

import base64
import os
from contextlib import contextmanager
from pathlib import Path
from threading import Thread

import pytest

from wam2layers.control_room.server import make_server

# Which graphics to use. "software" always works. "wsl-gpu" uses a real graphics card under
# WSL2, through Mesa's d3d12 driver.
GRAPHICS = {
    "software": (["--use-angle=swiftshader", "--enable-unsafe-swiftshader"], {}),
    "wsl-gpu": (
        ["--use-gl=angle", "--use-angle=gl-egl", "--ignore-gpu-blocklist"],
        {
            "GALLIUM_DRIVER": "d3d12",
            "MESA_D3D12_DEFAULT_ADAPTER_NAME": "NVIDIA",
            "LD_LIBRARY_PATH": "/usr/lib/wsl/lib",
        },
    ),
}


def find_browser() -> str | None:
    """A Chromium of Playwright, of any version, or CHROME from the environment."""
    if "CHROME" in os.environ:
        return os.environ["CHROME"]
    cache = Path.home() / ".cache/ms-playwright"
    found = [p for p in cache.glob("chromium-*/*/chrome") if p.is_file()]
    return (
        str(max(found, key=lambda p: int(p.parts[-3].split("-")[1]))) if found else None
    )


@contextmanager
def open_browser(graphics=None, **context):
    """Start a browser, and stop it afterwards."""
    playwright = pytest.importorskip("playwright.sync_api", reason="needs playwright")
    chrome = find_browser()
    if chrome is None:
        pytest.skip(
            "no Chromium found: run `playwright install chromium`, or set CHROME"
        )
    arguments, environment = GRAPHICS[
        graphics or os.environ.get("GRAPHICS", "software")
    ]
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=chrome,
            args=["--headless=new", "--hide-scrollbars", *arguments],
            env={**os.environ, **environment},
        )
        try:
            yield browser.new_context(**context)
        finally:
            browser.close()


@contextmanager
def serve(*config_files):
    """Start a server on a free port, and stop it afterwards."""
    server = make_server(config_files)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


# Run the model without the interface, and return the states after some of the steps. With
# `flush`, start counting again after each of them, like the output files of the Python model.
RUN = """
async ({id, steps, flush, settings}) => {
  const { createContext, createTarget } = await import("/js/gl.js");
  const { Input, Run } = await import("/js/model.js");
  const get = (path) => fetch(`/data/${encodeURIComponent(id)}/${path}`);
  const meta = await (await get("meta")).json();
  const gl = createContext(document.createElement("canvas"));
  const input = new Input(gl, meta);
  const loading = performance.now();
  for (let i = 0; i < input.count; i++)
    input.put(i, await (await get(`slice/${i}`)).arrayBuffer());
  const region = new Float32Array(await (await get("region")).arrayBuffer());
  const loaded = performance.now();
  const run = new Run(gl, input, region, settings);
  const encode = async (values) => {
    const reader = new FileReader();
    await new Promise((done) => { reader.onload = done; reader.readAsDataURL(new Blob([values])); });
    return reader.result.split(",")[1];
  };
  const states = [];
  if (flush) {
    const image = (texture, values) => {
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, meta.nlon, meta.nlat, gl.RGBA, gl.FLOAT, values);
    };
    for (const step of steps) {
      run.solve(step - run.solved);
      const values = run.read(run.head);
      states.push(await encode(values));
      const tracked = values.slice(0, values.length / 2).map((v, i) => (i % 4 < 2 ? v : 0));
      image(run.head.tracked, tracked);
      image(run.head.found, new Float32Array(tracked.length));
    }
    return { states, steps: run.steps, error: gl.getError() };
  }
  run.solve(Infinity);
  const last = run.read(run.at(run.steps));
  const stepped = performance.now();
  for (const step of steps ?? [run.steps]) states.push(await encode(run.read(run.at(step))));
  return { states, steps: run.steps, balance: run.balance, error: gl.getError(),
    loading: (loaded - loading) / 1000, stepping: (stepped - loaded) / 1000 };
}
"""


def run_model(page, url, case_id, steps=None, flush=False, **settings):
    """Returns the result of RUN, with the states as arrays [image, lat, lon, channel]."""
    if not page.url.startswith(url):
        page.goto(url + "/data/cases")
    result = page.evaluate(
        RUN, {"id": case_id, "steps": steps, "flush": flush, "settings": settings}
    )
    assert result["error"] == 0
    result["states"] = [base64.b64decode(s) for s in result["states"]]
    return result
