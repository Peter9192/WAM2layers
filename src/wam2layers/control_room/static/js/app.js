// The control room: connects the model, the scene and the controls.
//
// Two things happen side by side in each frame:
// - `solve`: the run is calculated as fast as possible, from its start to its end;
// - `clock`: the moment that you look at, anywhere in the part that has been calculated.

import { Camera } from "./camera.js";
import { Chart, unitFor } from "./chart.js";
import { createContext, isSoftware, rendererName } from "./gl.js";
import { landFraction, loadMap } from "./map.js";
import { Input, Run } from "./model.js";
import { format, fromColour, niceMax, PARTS, rampPixels } from "./palette.js";
import { Scene } from "./scene.js";

const RAD = Math.PI / 180;
const PLAY_SECONDS = 30; // to play a whole run at normal speed
const $ = (id) => document.getElementById(id);
const ICONS = { play: "M5 3l12 7-12 7z", pause: "M4 3h4v14H4zM12 3h4v14h-4z" };

class App {
  async start() {
    this.canvas = $("view");
    const probe = createContext(document.createElement("canvas"));
    this.renderer = rendererName(probe);
    probe.getExtension("WEBGL_lose_context")?.loseContext();
    this.software = isSoftware(this.renderer); // then the processor draws: do less
    document.body.classList.toggle("software", this.software);
    this.gl = createContext(this.canvas, !this.software);
    this.map = await loadMap();
    this.scene = new Scene(this.gl, this.map, this.software);
    this.chart = new Chart($("chart"));
    this.view = {
      layer: "both", air: true, found: true, wind: true, rainDrops: true, rain: false, all: false,
      lift: 1, smooth: true, brush: null,
    };
    this.scales = { air: 1, found: 1 };
    this.radius = 1.5;
    this.clock = { step: 0, playing: 0, speed: 1, until: null }; // until: on the way to this step
    this.spin = [0, 0];
    this.frames = [];
    this.quality = this.software ? 0.65 : 1;
    this.stepTime = 1; // ms, an estimate that is updated while running

    this.cases = await (await fetch("/data/cases")).json();
    for (const id of this.cases) $("case").add(new Option(id.replace(/^\d+-/, "").replaceAll("-", " "), id));
    this.connect();
    const wanted = new URLSearchParams(location.search);
    await this.openCase(this.cases.includes(wanted.get("case")) ? wanted.get("case") : this.cases[0]);
    if (wanted.get("play") !== "0") this.play(1);
    requestAnimationFrame((t) => this.frame(t));
  }

  // ---------------------------------------------------------------- cases and runs

  async openCase(id) {
    const ticket = (this.ticket = Symbol(id)); // a later choice makes this one outdated
    this.say(null);
    const get = async (path) => {
      const answer = await fetch(`/data/${encodeURIComponent(id)}/${path}`);
      if (!answer.ok) throw new Error(`Could not load ${path} of ${id}: ${answer.status} ${answer.statusText}`);
      return answer;
    };
    const meta = await (await get("meta")).json();
    const region = new Float32Array(await (await get("region")).arrayBuffer());
    if (this.ticket !== ticket) return;

    this.run?.dispose();
    this.input?.dispose();
    this.run = null;
    this.meta = meta;
    this.input = new Input(this.gl, meta);
    this.originalRegion = region;
    this.land = landFraction(this.map, meta);
    this.scene.setCase(this.input);
    const flat = this.camera?.flat ?? 0;
    this.camera = new Camera(this.scene.centre);
    this.camera.flat = this.flatTarget = Math.round(flat);
    this.home();
    this.run = new Run(this.gl, this.input, region, { correctFz: $("fix").checked });
    this.isOriginal = true;
    this.clock = { ...this.clock, step: 0, playing: 0, until: null };
    $("case").value = id;
    $("about").textContent = meta.about;
    $("kvf").value = meta.kvf;
    this.describe();
    this.newRun();

    // Load the input in the order in which the run needs it, a few at a time
    const order = meta.slices.map((_, i) => i);
    if (this.run.backward) order.reverse();
    this.loading = Promise.all(Array.from({ length: 5 }, async () => {
      while (order.length && this.ticket === ticket) {
        const index = order.shift();
        const data = await (await get(`slice/${index}`)).arrayBuffer();
        if (this.ticket !== ticket) return;
        this.input.put(index, data);
        this.dirty = true;
      }
    })).catch((error) => { if (this.ticket === ticket) this.fail(error); });
  }

  /** Everything that must be forgotten when the numbers of a new run come in. */
  newRun(until = this.run.steps) {
    this.result = null;
    this.started = performance.now();
    this.solveTime = null;
    this.scales = { air: 1, found: 1 };
    this.scaledTo = null;
    // Play the new run from its start, or go to its result as fast as possible
    const { clock } = this;
    if (clock.playing <= 0) Object.assign(clock, { playing: 0, until });
    clock.step = 0;
    this.scene.jump();
    this.say(null);
    this.showResult();
    this.dirty = true;
  }

  chooseRegion(place, radius = this.radius) {
    this.isOriginal = place === null;
    this.run.restart(place === null ? this.originalRegion : this.disc(place, radius));
    this.newRun();
  }

  /** Region with all cells within a distance (in degrees) of a place. */
  disc([x, y], radius) {
    const { nlat, nlon } = this.meta;
    const [x0, y0, dx, dy] = this.scene.origin;
    const region = new Float32Array(nlat * nlon);
    for (let j = 0; j < nlat; j++)
      for (let i = 0; i < nlon; i++) {
        const lat = y0 + j * dy, lon = x0 + i * dx;
        const h = Math.sin((lat - y) / 2) ** 2 + Math.cos(lat) * Math.cos(y) * Math.sin((lon - x) / 2) ** 2;
        if (2 * Math.asin(Math.sqrt(h)) <= radius * RAD) region[j * nlon + i] = 1;
      }
    const cell = this.cellAt([x, y]);
    if (cell) region[cell[1] * nlon + cell[0]] = 1;
    return region;
  }

  /** The grid cell at a place, or null outside the domain. */
  cellAt([x, y]) {
    const { nlat, nlon } = this.meta;
    const [x0, y0, dx, dy] = this.scene.origin;
    let i = Math.round((x - x0) / dx);
    const j = Math.round((y - y0) / dy);
    if (this.meta.periodic) i = ((i % nlon) + nlon) % nlon;
    return i >= 0 && i < nlon && j >= 0 && j < nlat ? [i, j] : null;
  }

  // ---------------------------------------------------------------- time

  play(direction) {
    const { clock, run } = this;
    if (direction > 0 && clock.step >= run.steps) this.seek(0);
    if (direction < 0 && clock.step <= 0) direction = 0;
    clock.playing = direction;
    clock.until = null;
    this.dirty = true;
  }

  seek(step) {
    this.clock.step = Math.min(this.run.solved, Math.max(0, step));
    this.clock.until = step > this.run.solved ? Math.min(step, this.run.steps) : null;
    this.scene.jump();
    this.dirty = true;
  }

  tick(seconds) {
    const { clock, run } = this;
    const before = clock.step;
    if (clock.until !== null) {
      clock.step = Math.min(run.solved, clock.until);
      if (clock.step === clock.until) { clock.until = null; this.scene.jump(); }
    } else if (clock.playing) {
      clock.step += clock.playing * clock.speed * (run.steps / PLAY_SECONDS) * seconds;
      if (clock.step >= run.solved) {
        clock.step = run.solved;
        if (run.done) clock.playing = 0;
      }
      if (clock.step <= 0 && clock.playing < 0) { clock.step = 0; clock.playing = 0; }
    }
    return clock.step - before;
  }

  /** Calculate further, but keep time for drawing. */
  solve() {
    const { run } = this;
    if (run.done || !run.canStep(run.solved)) return false;
    const budget = this.software ? 90 : 9; // ms
    run.wait(); // for the previous image, to time only the steps
    const start = performance.now();
    do {
      const fits = Math.max(1, Math.floor(budget / this.stepTime));
      const before = performance.now();
      const did = run.solve(fits);
      if (!did) break;
      run.wait();
      this.stepTime = 0.6 * this.stepTime + 0.4 * ((performance.now() - before) / did);
    } while (!run.done && performance.now() - start < budget);
    if (run.done) this.solveTime = performance.now() - this.started;
    return true;
  }

  // ---------------------------------------------------------------- drawing

  frame(now) {
    requestAnimationFrame((t) => this.frame(t));
    const seconds = Math.min(0.1, (now - (this.before ?? now)) / 1000);
    this.before = now;
    if (!this.run) return;
    try {
      const solving = this.solve();
      const moved = this.tick(seconds);
      this.moveCamera(seconds);
      if (!(solving || moved || this.dirty)) { this.frames = []; return; }
      this.dirty = false;
      this.frames.push(now);
      if (this.frames.length > 60) this.frames.shift();
      this.draw(moved, seconds);
    } catch (error) { this.fail(error); }
  }

  draw(moved, seconds) {
    const { run, clock, scene, canvas } = this;
    this.adaptQuality();
    const ratio = Math.min(2, devicePixelRatio) * this.quality;
    const [w, h] = [canvas.clientWidth, canvas.clientHeight].map((v) => Math.max(1, Math.round(v * ratio)));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }

    this.updateScales();
    this.state = run.at(Math.floor(clock.step));
    const time = this.modelSeconds();
    const { dt } = this;
    scene.updateFields(run, this.state, time, this.view.smooth);
    if (this.input.around(time).present) scene.moveParticles(moved * dt * (run.backward ? -1 : 1));
    scene.draw(this.camera, this.view, this.scales, clock.playing ? seconds * Math.min(2, clock.speed) : 0);

    this.chart.draw({ run, now: time, present: this.input.present, hover: this.chartHover });
    this.showClock(time);
    this.showTip();
    if (run.done && !this.result) this.showResult();
    this.showStatus();
  }

  get dt() { return this.run.settings.timestep; }
  modelSeconds() { return this.run.seconds(this.clock.step); }

  /** The legends cover the whole run, so that colours don't change while playing. */
  updateScales() {
    const { run } = this;
    const key = `${run.id} ${run.balance.length} ${this.view.layer}`;
    if (this.scaledTo === key) return;
    this.scaledTo = key;
    const most = (f) => niceMax(Math.max(...run.balance.map(f)) || 0);
    const { layer } = this.view;
    this.scales = {
      air: most((b) => Math.max(layer === "lower" ? 0 : b.maxUpper, layer === "upper" ? 0 : b.maxLower)),
      found: most((b) => b.maxFound),
    };
    for (const [name, element] of [["air", $("air-scale")], ["found", $("found-scale")]]) {
      const max = this.scales[name];
      const labels = [0, 0.5, 1].map((t) => `<span style="left:${t * 100}%">${format(fromColour(t, max))}${t === 1 ? " mm" : ""}</span>`);
      element.querySelector("div").innerHTML = labels.join("");
    }
  }

  /** Draw fewer pixels when the images come too slowly. */
  adaptQuality() {
    const n = this.frames.length;
    if (!this.run.done) { this.frames = []; return; }
    if (n < 20 || performance.now() - (this.adapted ?? 0) < 1500) return;
    const milliseconds = (this.frames[n - 1] - this.frames[0]) / (n - 1);
    if (milliseconds > 45 && this.quality > 0.5) this.quality *= 0.85;
    else return;
    this.adapted = performance.now();
    this.frames = [];
  }

  // ---------------------------------------------------------------- camera

  /** The camera position that shows the whole domain, between the panels. */
  home(animate = false) {
    const { meta, scene, camera } = this;
    const [w, h] = [innerWidth, innerHeight];
    const small = w < 900;
    const [left, right, bottom] = small ? [0, 0, 180] : [350, 280, 195];
    camera.shift = [(left - right) / w, bottom / h];
    camera.aspect = w / h;
    const half = Math.tan(camera.fov / 2);
    const across = (meta.nlon * meta.dlon * RAD * Math.cos(scene.centre[1])) / 2;
    const along = (meta.nlat * Math.abs(meta.dlat) * RAD) / 2;
    const distance = 1.12 * Math.max(across / (half * camera.aspect * (1 - (left + right) / w)), along / (half * (1 - bottom / h)));
    const target = { x: 0, y: scene.centre[1], distance: Math.min(3.4, distance), tilt: 0.55, bearing: 0 };
    this.spin = [0, 0];
    if (animate) this.flight = target;
    else Object.assign(camera, target);
    this.dirty = true;
  }

  moveCamera(seconds) {
    const { camera } = this;
    if (this.flight) {
      const f = 1 - Math.exp(-seconds * 6);
      let left = 0;
      for (const [key, value] of Object.entries(this.flight)) {
        camera[key] += (value - camera[key]) * f;
        left += Math.abs(value - camera[key]);
      }
      if (left < 1e-3) this.flight = null;
      this.dirty = true;
    }
    if (camera.flat !== this.flatTarget) {
      const step = Math.sign(this.flatTarget - camera.flat) * seconds * 1.6;
      camera.flat = Math.abs(this.flatTarget - camera.flat) <= Math.abs(step) ? this.flatTarget : camera.flat + step;
      this.dirty = true;
    }
    if (!this.pointer && Math.hypot(...this.spin) > 1e-4) {
      camera.x += this.spin[0] * seconds;
      camera.y += this.spin[1] * seconds;
      const slower = Math.exp(-seconds * 2.5);
      this.spin = this.spin.map((v) => v * slower);
      this.dirty = true;
    }
    camera.update();
  }

  // ---------------------------------------------------------------- words and numbers

  describe() {
    const back = this.run.backward;
    $("question").textContent = back ? "Where did this rain come from?" : "Where does this evaporation rain out?";
    $("found-title").textContent = back ? "Evaporation that became this rain" : "Rain from this evaporation";
    $("direction").textContent = back ? "tracking back in time ←" : "tracking forward in time →";
    $("chips").innerHTML = [["found", back ? "evaporated" : "rained out"], ["lower", "in the lower layer"], ["upper", "in the upper layer"], ["lost", back ? "came in over the edge" : "left over the edge"]]
      .map(([k, name]) => `<span><i style="background:${PARTS[k]}"></i>${name}</span>`).join("");
    for (const [name, element] of [["air", $("air-scale")], ["found", $("found-scale")]]) {
      element.innerHTML = '<canvas width="256" height="1"></canvas><div></div>';
      const pixels = new ImageData(new Uint8ClampedArray(rampPixels([name])), 256, 1);
      element.querySelector("canvas").getContext("2d").putImageData(pixels, 0, 0);
    }
    this.kvfText();
  }

  kvfText() {
    $("kvf-value").textContent = $("kvf").value;
    $("radius-value").textContent = `${this.radius}°`;
  }

  date(seconds) {
    const { slices, sliceSeconds } = this.meta;
    const slice = Math.min(slices.length - 1, Math.floor(seconds / sliceSeconds + 1e-6));
    const label = slices[slice];
    const minutes = Math.round((seconds - slice * sliceSeconds) / 60 + Number(label.slice(11, 13)) * 60 + Number(label.slice(14, 16)));
    const month = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ")[label.slice(5, 7) - 1];
    const two = (n) => String(n).padStart(2, "0");
    return `${Number(label.slice(8, 10))} ${month} ${label.slice(0, 4)}, ${two(Math.floor(minutes / 60))}:${two(minutes % 60)}`;
  }

  showClock(time) {
    const text = this.date(time);
    if ($("time").textContent !== text) $("time").textContent = text;
    const chart = $("chart");
    chart.setAttribute("aria-valuemin", 0);
    chart.setAttribute("aria-valuemax", this.run.steps);
    chart.setAttribute("aria-valuenow", Math.floor(this.clock.step));
    chart.setAttribute("aria-valuetext", text);
    const playing = this.clock.playing > 0;
    $("play-icon").setAttribute("d", playing ? ICONS.pause : ICONS.play);
    $("play").setAttribute("aria-label", playing ? "Pause" : "Play");
    $("rewind").setAttribute("aria-pressed", this.clock.playing < 0);
    $("original").disabled = this.isOriginal;
  }

  /** The answer, when the run is done. Before that: how far it is. */
  showResult() {
    const { run, meta } = this;
    if (!run.done) {
      $("answer").innerHTML = "<p>Calculating…</p>";
      $("note").textContent = "";
      return;
    }
    const end = run.balance.at(-1);
    const values = run.read(run.at(run.steps));
    const cells = meta.nlat * meta.nlon;
    let onLand = 0, all = 0;
    for (let n = 0; n < cells; n++) {
      const found = values[4 * (cells + n)] + values[4 * (cells + n) + 1];
      const amount = found * meta.area[Math.floor(n / meta.nlon)];
      all += amount;
      onLand += amount * this.land[n];
    }
    const total = end.tagged + end.gained;
    const land = all ? (end.found * onLand) / all : 0;
    const left = end.upper + end.lower;
    const unit = unitFor(total);
    this.result = { runId: run.id, total, land, sea: end.found - land, left, lost: end.lost, found: end.found };
    const back = run.backward;
    const period = `${this.date(Math.max(meta.start, meta.tagStart))} to ${this.date(Math.min(meta.end, meta.tagEnd))}`;
    if (total < 1e-9) {
      $("answer").innerHTML = `<p>${back ? "It didn't rain" : "Nothing evaporated"} here from ${period}. Click somewhere else.</p>`;
      $("note").textContent = "";
      return;
    }
    const share = (v) => { const p = (100 * v) / total; return p > 0 && p < 1 ? "<1%" : `${Math.round(p)}%`; };
    const digits = Math.max(0, 2 - Math.floor(Math.log10(total * unit.factor)));
    const amount = (v) => (v * unit.factor).toFixed(digits);
    const lines = [
      [PARTS.found, back ? "Evaporated from the sea" : "Rained on the sea", this.result.sea],
      ["#f2a57f", back ? "Evaporated from land" : "Rained on land", land],
      [PARTS.lost, back ? "Came in over the edge" : "Left over the edge", end.lost],
      [PARTS.lower, back ? "In the air before the data starts" : "Still in the air", left],
    ];
    $("answer").innerHTML = `<p>${amount(total)} ${unit.name} of ${back ? "rain fell on" : "water evaporated from"} the yellow region, from ${period}.</p>
      <div class="bar">${lines.map(([c, , v]) => `<i style="background:${c};flex:${Math.max(0, v / total)}"></i>`).join("")}</div>
      <div class="parts">${lines.map(([c, name, v]) => `<i style="background:${c}"></i><span>${name}</span><b>${share(v)}</b><span>${amount(v)}</span>`).join("")}</div>`;
    const error = Math.abs(end.found + left + end.lost - total) / total;
    $("note").textContent = `Click on the map to choose another region, or drag one with the shift key. ${error < 1e-5 ? "The water balance closes." : `The water balance has an error of ${format(100 * error, 1)}%.`}`;
  }

  showStatus() {
    const n = this.frames.length;
    const now = performance.now();
    const key = `${this.run.id} ${this.run.done}`; // never leave an old text when the drawing stops
    if (now - (this.statusAt ?? 0) < 400 && key === this.statusKey) return;
    this.statusAt = now;
    this.statusKey = key;
    this.fps = n > 10 ? (1000 * (n - 1)) / (this.frames[n - 1] - this.frames[0]) : null;
    const { run, input } = this;
    const loaded = input.present.reduce((a, b) => a + b, 0);
    const state = run.done
      ? `${run.steps} steps in ${(this.solveTime / 1000).toFixed(2)} s`
      : loaded < input.count ? `loading input: ${loaded} of ${input.count} times` : `step ${run.solved} of ${run.steps}`;
    $("status").innerHTML = `<span>${state} · grid ${this.meta.nlon} × ${this.meta.nlat} · input ${input.megabytes.toFixed(0)} MB on the graphics card</span>
      <span></span>`;
    $("status").lastElementChild.textContent = `${this.fps ? `${this.fps.toFixed(0)} frames/s · ` : ""}${this.software ? "software renderer: " : ""}${this.renderer.replace(/^ANGLE \([^,]*, /, "").replace(/\(0x.*?\)|, [^,]*\)?$/g, "")} · map: Natural Earth`;
  }

  /** The numbers under the pointer. */
  showTip() {
    const tip = $("tip");
    const hover = this.hover;
    if (this.chartHover != null) return this.showChartTip();
    const cell = hover && !this.pointer && this.cellAt(hover.place);
    this.view.brush = cell ? [...hover.place, this.radius * RAD, 1] : null;
    if (!cell) { tip.hidden = true; return; }
    const [tracked, found] = this.run.readCell(this.state, ...cell);
    const { water, wind, other } = this.scene.readCell(...cell);
    const { lat0, dlat, lon0, dlon } = this.meta;
    const lat = lat0 + cell[1] * dlat, lon = ((lon0 + cell[0] * dlon + 540) % 360) - 180;
    const speed = (u, v) => `${format(Math.hypot(u, v))} m/s`;
    this.tip = {
      cell, step: this.state.step, upper: tracked[0], lower: tracked[1], found: found[0] + found[1],
      rain: water[3], all: other[1],
    };
    const back = this.run.backward;
    const rows = [
      ["Tracked, upper layer", `${format(tracked[0])} mm`],
      ["Tracked, lower layer", `${format(tracked[1])} mm`],
      [back ? "Evaporation found so far" : "Rained out so far", `${format(this.tip.found)} mm`],
      ["All water in the air", `${format(other[1], 3)} mm`],
      ["Rain now", `${format(water[3])} mm/h`],
      ["Evaporation now", `${format(other[2])} mm/h`],
      ["Wind, upper and lower", `${speed(wind[0], wind[1])}, ${speed(wind[2], wind[3])}`],
    ];
    tip.innerHTML = `<strong>${Math.abs(lat).toFixed(2)}° ${lat >= 0 ? "N" : "S"}, ${Math.abs(lon).toFixed(2)}° ${lon >= 0 ? "E" : "W"}</strong><table>${rows.map(([a, b]) => `<tr><td>${a}</td><td>${b}</td></tr>`).join("")}</table>`;
    this.placeTip(hover.x, hover.y);
  }

  showChartTip() {
    const { run } = this;
    const b = run.balance.reduce((a, b) => Math.abs(b.seconds - this.chartHover) < Math.abs(a.seconds - this.chartHover) ? b : a);
    const unit = unitFor(run.balance.at(-1).tagged);
    const back = run.backward;
    const rows = [["lost", back ? "came in over the edge" : "left over the edge"], ["upper", "in the upper layer"], ["lower", "in the lower layer"], ["found", back ? "evaporated" : "rained out"]];
    $("tip").innerHTML = `<strong>${this.date(b.seconds)}</strong><table>${rows.map(([k, name]) => `<tr><td><i style="display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:6px;background:${PARTS[k]}"></i>${name}</td><td>${format(b[k] * unit.factor)} ${unit.name}</td></tr>`).join("")}</table>`;
    const box = $("chart").getBoundingClientRect();
    this.placeTip(box.left + this.chart.x(b.seconds), box.top - 120);
  }

  placeTip(x, y) {
    const tip = $("tip");
    tip.hidden = false;
    const { offsetWidth: w, offsetHeight: h } = tip;
    tip.style.left = `${Math.min(innerWidth - w - 8, x + 18 + w > innerWidth ? x - w - 14 : x + 18)}px`;
    tip.style.top = `${Math.max(8, Math.min(innerHeight - h - 8, y + 14))}px`;
  }

  say(text) {
    $("message").hidden = !text;
    $("message").textContent = text ?? "";
  }
  fail(error) {
    console.error(error);
    this.say(error.message);
  }

  async save() {
    const values = this.run.read(this.state);
    const answer = await fetch(`/data/${encodeURIComponent(this.meta.id)}/netcdf/${this.run.seconds(this.state.step)}`, { method: "POST", body: values });
    if (!answer.ok) throw new Error(`Could not save: ${answer.statusText}`);
    const link = document.createElement("a");
    link.href = URL.createObjectURL(await answer.blob());
    link.download = /filename="(.*)"/.exec(answer.headers.get("Content-Disposition"))[1];
    link.click();
    URL.revokeObjectURL(link.href);
  }

  // ---------------------------------------------------------------- controls

  connect() {
    const on = (id, event, f) => $(id).addEventListener(event, (e) => {
      try { Promise.resolve(f(e)).catch((error) => this.fail(error)); } catch (error) { this.fail(error); }
      this.dirty = true;
    });
    on("case", "change", (e) => this.openCase(e.target.value).then(() => this.play(1)));
    on("play", "click", () => this.play(this.clock.playing > 0 ? 0 : 1));
    on("rewind", "click", () => this.play(this.clock.playing < 0 ? 0 : -1));
    on("first", "click", () => { this.clock.playing = 0; this.seek(0); });
    on("last", "click", () => { this.clock.playing = 0; this.seek(this.run.steps); });
    on("speed", "change", (e) => { this.clock.speed = Number(e.target.value); });
    on("original", "click", () => this.chooseRegion(null));
    on("home", "click", () => this.home(true));
    on("projection", "click", (e) => {
      this.flatTarget = this.flatTarget ? 0 : 1;
      e.target.textContent = this.flatTarget ? "Globe" : "Flat map";
    });
    on("save", "click", () => this.save());
    for (const [id, name] of [["show-air", "air"], ["show-found", "found"], ["show-wind", "wind"], ["show-drops", "rainDrops"], ["show-rain", "rain"], ["show-all", "all"]])
      on(id, "change", (e) => { this.view[name] = e.target.checked; });
    on("cells", "change", (e) => { this.view.smooth = !e.target.checked; });
    on("lift", "input", (e) => { this.view.lift = Number(e.target.value); });
    on("radius", "input", (e) => { this.radius = Number(e.target.value); this.kvfText(); });
    const changeModel = () => {
      this.kvfText();
      const now = this.clock.until ?? Math.floor(this.clock.step); // stay at this moment
      this.run.restart(this.run.region, { kvf: Number($("kvf").value), correctFz: $("fix").checked });
      this.newRun(now);
    };
    on("kvf", "input", changeModel);
    on("fix", "change", changeModel);
    const layers = [...$("layer").querySelectorAll("button")];
    const chooseLayer = (value) => {
      this.view.layer = value;
      for (const b of layers) b.setAttribute("aria-pressed", b.dataset.value === value);
      this.dirty = true;
    };
    layers.forEach((b) => b.addEventListener("click", () => chooseLayer(b.dataset.value)));
    chooseLayer("both");

    addEventListener("resize", () => { this.dirty = true; });
    addEventListener("keydown", (e) => {
      if (e.target.matches("select, input") || e.ctrlKey || e.metaKey) return;
      const action = {
        " ": () => $("play").click(), r: () => $("rewind").click(), Home: () => $("first").click(), End: () => $("last").click(),
        // Arrows go to the left and right on the timeline, whatever the tracking direction
        ArrowLeft: () => this.stepBy(-1), ArrowRight: () => this.stepBy(1),
        "+": () => { this.camera.distance *= 0.85; }, "-": () => { this.camera.distance = Math.min(4, this.camera.distance / 0.85); },
      }[e.key];
      if (!action || (e.key === " " && e.target.matches("button, summary"))) return;
      e.preventDefault();
      action();
      this.dirty = true;
    });
    this.connectGlobe();
    this.connectChart();
    this.canvas.addEventListener("webglcontextlost", () => this.say("The browser took the graphics card away. Reload the page to start again."));
  }

  stepBy(n) {
    this.clock.playing = 0;
    this.seek(Math.floor(this.clock.step) + (this.run.backward ? -n : n));
  }

  connectGlobe() {
    const { canvas } = this;
    const image = (e) => [(e.clientX / canvas.clientWidth) * 2 - 1, 1 - (e.clientY / canvas.clientHeight) * 2];
    const pointers = new Map();
    canvas.addEventListener("pointerdown", (e) => {
      if (!this.run) return;
      canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, e);
      this.flight = null;
      this.spin = [0, 0];
      const place = this.camera.pick(image(e));
      const mode = e.shiftKey && e.button === 0 ? "region" : e.button === 2 || e.ctrlKey ? "tilt" : "turn";
      this.pointer = { mode, place, x: e.clientX, y: e.clientY, moved: 0, time: e.timeStamp, last: [this.camera.x, this.camera.y] };
      if (mode === "region" && place && this.cellAt(place)) this.chooseRegion(place);
      canvas.classList.add("dragging");
      this.dirty = true;
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!this.run) return;
      const point = image(e);
      const place = this.camera.pick(point);
      this.hover = place && e.pointerType !== "touch" ? { place, x: e.clientX, y: e.clientY } : null;
      this.dirty = true;
      const p = this.pointer;
      if (!p) return;
      const [dx, dy] = [e.clientX - p.x, e.clientY - p.y];
      p.moved += Math.abs(dx) + Math.abs(dy);
      if (pointers.size === 2) { // pinch
        const gap = () => { const [a, b] = [...pointers.values()]; return Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY); };
        const before = gap();
        pointers.set(e.pointerId, e);
        this.zoom(before / Math.max(1, gap()));
        p.place = this.camera.pick(point);
      } else if (p.mode === "region") {
        if (place && this.cellAt(place)) this.chooseRegion(place);
      } else if (p.mode === "tilt") {
        this.camera.bearing += dx * 0.006;
        this.camera.tilt = Math.min(1.35, Math.max(0, this.camera.tilt - dy * 0.006));
      } else if (p.moved > 4) {
        const { camera } = this;
        if (p.place && place) camera.drag(p.place, point);
        else { camera.x -= dx * 0.002 * camera.distance; camera.y += dy * 0.002 * camera.distance; p.place = null; }
        const seconds = Math.max(0.004, (e.timeStamp - p.time) / 1000);
        const limit = (v) => Math.min(3, Math.max(-3, v));
        this.spin = [limit((camera.x - p.last[0]) / seconds), limit((camera.y - p.last[1]) / seconds)];
        p.last = [camera.x, camera.y];
      }
      Object.assign(p, { x: e.clientX, y: e.clientY, time: e.timeStamp });
      pointers.set(e.pointerId, e);
    });
    const up = (e) => {
      pointers.delete(e.pointerId);
      const p = this.pointer;
      if (!p || pointers.size) return;
      this.pointer = null;
      canvas.classList.remove("dragging");
      if (e.timeStamp - p.time > 60) this.spin = [0, 0]; // held still before letting go
      if (e.type === "pointerup" && p.mode === "turn" && p.moved <= 4 && p.place && this.cellAt(p.place)) this.chooseRegion(p.place);
      this.dirty = true;
    };
    canvas.addEventListener("pointerup", up);
    canvas.addEventListener("pointercancel", up);
    canvas.addEventListener("pointerleave", () => { this.hover = null; this.dirty = true; });
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    canvas.addEventListener("wheel", (e) => {
      e.preventDefault();
      if (!this.run) return;
      this.flight = null;
      const point = image(e), place = this.camera.pick(point);
      this.zoom(Math.exp(Math.max(-60, Math.min(60, e.deltaY)) * 0.0025));
      if (place) this.camera.drag(place, point); // keep the same place under the pointer
      this.dirty = true;
    }, { passive: false });
  }

  zoom(factor) {
    this.camera.distance = Math.min(4, Math.max(this.scene.size * 0.15, this.camera.distance * factor));
    this.camera.update();
  }

  connectChart() {
    const canvas = $("chart");
    const time = (e) => this.chart.seconds(e.clientX - canvas.getBoundingClientRect().left);
    let dragging = false;
    const go = (e) => {
      this.clock.playing = 0;
      this.seek(this.run.stepAt(time(e)));
    };
    canvas.addEventListener("pointerdown", (e) => { if (!this.run) return; dragging = true; canvas.setPointerCapture(e.pointerId); go(e); });
    canvas.addEventListener("pointermove", (e) => {
      if (!this.run) return;
      this.chartHover = time(e);
      if (dragging) go(e);
      this.dirty = true;
    });
    canvas.addEventListener("pointerup", () => { dragging = false; });
    canvas.addEventListener("pointerleave", () => { this.chartHover = null; $("tip").hidden = true; this.dirty = true; });
  }
}

const app = new App();
window.controlRoom = app; // for tests, and for curious people with a console
app.start().catch((error) => app.fail(error));
