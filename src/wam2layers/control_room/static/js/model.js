// The model, without anything about the screen.
//
//   const input = new Input(gl, meta)          the meteorology, on the graphics card
//   input.put(i, data)                         add one time
//   const run = new Run(gl, input, region)     one experiment
//   run.solve(100)                             calculate at most 100 steps further
//   run.at(step)                               the state at any step that has been calculated
//
// A state is never changed: a step makes a new one. So it is safe to keep some of them, and
// going back in time is: take a kept state and repeat the steps from there. That gives
// exactly the same numbers, unlike running the model backward (mixing can't be undone).

import { createProgram, createTarget, createTexture, VERTEX_FULL } from "./gl.js";
import { FLUXES, STEP, TOTALS } from "./model-shaders.js";

const KEEP = 96; // number of states to keep for rewinding

export class Input {
  constructor(gl, meta) {
    this.gl = gl;
    this.meta = meta;
    this.count = meta.slices.length;
    const most = gl.getParameter(gl.MAX_ARRAY_TEXTURE_LAYERS);
    const megabytes = (this.count * meta.nlat * meta.nlon * 32) / 1e6;
    if (this.count > most || megabytes > 1500)
      throw new Error(`This case is too large to keep on the graphics card (${this.count} times, ${megabytes.toFixed(0)} MB). Choose a shorter period or a smaller domain.`);
    const layers = { layers: this.count };
    this.flux = createTexture(gl, gl.RGBA32F, meta.nlon, meta.nlat, layers);
    this.store = createTexture(gl, gl.RGBA32F, meta.nlon, meta.nlat, layers);
    this.present = new Uint8Array(this.count);
    this.megabytes = megabytes;

    const rows = new Float32Array(meta.nlat * 4);
    meta.area.forEach((area, j) => rows.set([area, meta.dx[j]], 4 * j));
    this.grid = createTexture(gl, gl.RGBA32F, 1, meta.nlat);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 1, meta.nlat, gl.RGBA, gl.FLOAT, rows);
  }

  /** Add the input at time number `index`: two images, as sent by the server. */
  put(index, buffer) {
    const { gl, meta } = this;
    const values = new Float32Array(buffer);
    const half = values.length / 2;
    if (half !== meta.nlat * meta.nlon * 4) throw new Error("Input has the wrong size");
    [this.flux, this.store].forEach((texture, i) => {
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, texture);
      gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, index, meta.nlon, meta.nlat, 1,
        gl.RGBA, gl.FLOAT, values.subarray(i * half, (i + 1) * half));
    });
    this.present[index] = 1;
  }

  /** The two input times around a moment (in seconds), and how far it is between them. */
  around(seconds) {
    const x = seconds / this.meta.sliceSeconds;
    const slices = [Math.floor(x), Math.ceil(x)];
    return { slices, weight: x - slices[0], present: slices.every((i) => this.present[i]) };
  }

  dispose() {
    for (const t of [this.flux, this.store, this.grid]) this.gl.deleteTexture(t);
  }
}

let runs = 0;

export class Run {
  constructor(gl, input, region, settings = {}) {
    const { meta } = input;
    this.gl = gl;
    this.id = ++runs;
    this.input = input;
    this.region = region;
    this.settings = { kvf: meta.kvf, correctFz: false, timestep: meta.timestep, ...settings };
    this.backward = meta.direction === "backward";
    const dt = this.settings.timestep;
    this.steps = Math.floor((meta.end - meta.start) / dt + 1e-9);
    this.stride = Math.max(1, Math.ceil(this.steps / KEEP));

    this.fluxes = createProgram(gl, VERTEX_FULL, FLUXES);
    this.step = createProgram(gl, VERTEX_FULL, STEP);
    this.sums = createProgram(gl, VERTEX_FULL, TOTALS);
    this.nothing = gl.createVertexArray();
    this.stable = createTexture(gl, gl.RGBA32F, meta.nlon, meta.nlat);
    this.stableTarget = createTarget(gl, [this.stable]);
    this.totals = createTexture(gl, gl.RGBA32F, 4, meta.nlat);
    this.totalsTarget = createTarget(gl, [this.totals]);
    this.regionTexture = createTexture(gl, gl.R32F, meta.nlon, meta.nlat);
    this.free = [];
    this.restart(region);
  }

  /** Start again, for another region or with other settings. */
  restart(region = this.region, settings = {}) {
    const { gl, input: { meta } } = this;
    this.free.push(...this._inUse());
    this.id = ++runs;
    this.region = region;
    Object.assign(this.settings, settings);
    gl.bindTexture(gl.TEXTURE_2D, this.regionTexture);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, meta.nlon, meta.nlat, gl.RED, gl.FLOAT, region);

    const first = this._newState(0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, first.target);
    gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
    gl.clearBufferfv(gl.COLOR, 1, [0, 0, 0, 0]);
    this.kept = new Map([[0, first]]);
    this.head = null; // the last calculated state
    this.current = first; // the state that at() gave last
    this.solved = 0; // number of steps that have been calculated
    this.balance = [this._measure(first)]; // one for each kept state
  }

  get done() { return this.solved === this.steps; }

  /** Model time after a number of steps, in seconds since the first input time. */
  seconds(step) {
    const { meta } = this.input;
    const dt = this.settings.timestep;
    return this.backward ? meta.end - step * dt : meta.start + step * dt;
  }

  /** The step that is closest to a model time. */
  stepAt(seconds) {
    const { meta } = this.input;
    const passed = this.backward ? meta.end - seconds : seconds - meta.start;
    return Math.min(this.steps, Math.max(0, Math.round(passed / this.settings.timestep)));
  }

  /** Is the input there for the next step? */
  canStep(step) {
    if (step >= this.steps) return false;
    const [a, b] = [this.seconds(step), this.seconds(step + 1)];
    return [a, (a + b) / 2, b].every((t) => this.input.around(t).present);
  }

  /** Calculate at most `count` steps further. Returns how many it did. */
  solve(count) {
    let state = this.kept.get(this.solved) ?? this.head;
    let did = 0;
    while (did < count && this.canStep(this.solved)) {
      const next = this._advance(state);
      this._release(state);
      state = next;
      this.solved = next.step;
      did++;
      if (next.step % this.stride === 0 || this.done) {
        this.kept.set(next.step, next);
        this.balance.push(this._measure(next));
      }
    }
    this.head = state;
    return did;
  }

  /** The state after `step` steps. Only steps that have been solved are available. */
  at(step) {
    if (step > this.solved) throw new Error(`Step ${step} has not been calculated yet`);
    if (step === this.solved && this.head) return this.head; // while following the run
    let state = this.current;
    const nearest = this.kept.get(step) ?? this.kept.get(Math.floor(step / this.stride) * this.stride);
    if (state.step > step || state.step < nearest.step) state = nearest;
    while (state.step < step) {
      const next = this._advance(state);
      this._release(state, this.current);
      state = next;
    }
    if (state !== this.current) {
      const previous = this.current;
      this.current = state;
      this._release(previous);
    }
    return state;
  }

  /** All numbers of a state: two images of nlat x nlon x 4. */
  read(state) {
    const { gl, input: { meta } } = this;
    const size = meta.nlat * meta.nlon * 4;
    const values = new Float32Array(2 * size);
    gl.bindFramebuffer(gl.FRAMEBUFFER, state.target);
    for (let i = 0; i < 2; i++) {
      gl.readBuffer(gl.COLOR_ATTACHMENT0 + i);
      gl.readPixels(0, 0, meta.nlon, meta.nlat, gl.RGBA, gl.FLOAT, values.subarray(i * size, (i + 1) * size));
    }
    gl.readBuffer(gl.COLOR_ATTACHMENT0);
    return values;
  }

  /** The numbers of one grid cell. */
  readCell(state, i, j) {
    const { gl } = this;
    const values = [new Float32Array(4), new Float32Array(4)];
    gl.bindFramebuffer(gl.FRAMEBUFFER, state.target);
    values.forEach((v, n) => {
      gl.readBuffer(gl.COLOR_ATTACHMENT0 + n);
      gl.readPixels(i, j, 1, 1, gl.RGBA, gl.FLOAT, v);
    });
    gl.readBuffer(gl.COLOR_ATTACHMENT0);
    return values;
  }

  /** Wait until the graphics card has done everything that was asked. */
  wait() { this.readCell(this.kept.get(0), 0, 0); }

  _advance(state) {
    const { gl, input, settings } = this;
    const { meta } = input;
    const [a, b] = [this.seconds(state.step), this.seconds(state.step + 1)];
    const from = input.around(a), to = input.around(b), mid = input.around((a + b) / 2);
    const next = this._newState(state.step + 1);
    const common = {
      uFlux: input.flux, uStore: input.store, uGrid: input.grid, uDy: meta.dy,
      uDt: settings.timestep, uPeriodic: meta.periodic,
      uFromSlices: from.slices, uFromWeight: from.weight,
      uToSlices: to.slices, uToWeight: to.weight,
      uMidSlices: mid.slices, uMidWeight: mid.weight,
    };
    gl.bindVertexArray(this.nothing);
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    gl.viewport(0, 0, meta.nlon, meta.nlat);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.stableTarget);
    this.fluxes.use().set(common);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.bindFramebuffer(gl.FRAMEBUFFER, next.target);
    this.step.use().set({
      ...common, uStable: this.stable, uTracked: state.tracked, uFound: state.found,
      uRegion: this.regionTexture, uTagging: a >= meta.tagStart && a <= meta.tagEnd,
      uBackward: this.backward, uCorrectFz: settings.correctFz, uKvf: settings.kvf,
    });
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    return next;
  }

  /** Water balance of a state. Water in Gt (1 Gt = 1 km3), maxima in mm. */
  _measure(state) {
    const { gl, input: { meta } } = this;
    gl.bindVertexArray(this.nothing);
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    gl.viewport(0, 0, 4, meta.nlat);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.totalsTarget);
    this.sums.use().set({ uTracked: state.tracked, uFound: state.found });
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    const rows = new Float32Array(4 * meta.nlat * 4);
    gl.readPixels(0, 0, 4, meta.nlat, gl.RGBA, gl.FLOAT, rows);

    const sum = new Array(8).fill(0), most = new Array(8).fill(0);
    for (let j = 0; j < meta.nlat; j++)
      for (let k = 0; k < 8; k++) {
        sum[k] += (rows[16 * j + k] * meta.area[j]) / 1e12;
        most[k] = Math.max(most[k], rows[16 * j + 8 + k]);
      }
    return {
      step: state.step, seconds: this.seconds(state.step),
      upper: sum[0], lower: sum[1], lost: sum[2], gained: sum[3],
      found: sum[4] + sum[5], tagged: sum[6],
      maxUpper: most[0], maxLower: most[1], maxFound: most[4] + most[5],
    };
  }

  _newState(step) {
    const { gl, input: { meta } } = this;
    const state = this.free.pop() ?? (() => {
      const [tracked, found] = [0, 1].map(() => createTexture(gl, gl.RGBA32F, meta.nlon, meta.nlat));
      return { tracked, found, target: createTarget(gl, [tracked, found]) };
    })();
    return Object.assign(state, { step });
  }

  _inUse() {
    if (!this.kept) return [];
    return [...new Set([...this.kept.values(), this.current, this.head])].filter(Boolean);
  }

  /** Reuse the memory of a state, unless somebody still needs it. */
  _release(state, alsoKeep) {
    if (state === this.current || state === alsoKeep || this.kept.get(state.step) === state) return;
    if (state === this.head) this.head = null;
    this.free.push(state);
  }

  dispose() {
    const { gl } = this;
    for (const s of [...this.free, ...this._inUse()]) {
      gl.deleteFramebuffer(s.target);
      gl.deleteTexture(s.tracked);
      gl.deleteTexture(s.found);
    }
    for (const t of [this.stable, this.totals, this.regionTexture]) gl.deleteTexture(t);
    for (const t of [this.stableTarget, this.totalsTarget]) gl.deleteFramebuffer(t);
    for (const p of [this.fluxes, this.step, this.sums]) gl.deleteProgram(p.program);
    gl.deleteVertexArray(this.nothing);
  }
}
