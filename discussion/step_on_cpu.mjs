// Does a live page need shaders, or Rust? The backward step of model-shaders.js in plain
// JavaScript, on one thread. Only for timing: no forward tracking, no periodic boundary.
// See step_on_cpu.py for how to run it.
import { readFileSync, writeFileSync } from "node:fs";

const folder = process.argv[2];
const meta = JSON.parse(readFileSync(`${folder}/meta.json`));
const read = (name) => new Float32Array(new Uint8Array(readFileSync(`${folder}/${name}`)).buffer);
const region = read("region.bin"), slices = meta.slices.map((_, i) => read(`${i}.bin`));
const { nlat, nlon, area, dx, dy, kvf, timestep: dt } = meta;
const n = nlat * nlon;
const make = () => new Float32Array(n);
const pair = () => [make(), make()]; // upper, lower

// Unpack once, to have one array for each variable
const input = slices.map((s) => {
  const v = Array.from({ length: 8 }, make);
  for (let c = 0; c < n; c++) for (let k = 0; k < 4; k++) { v[k][c] = s[4 * c + k]; v[4 + k][c] = s[4 * (n + c) + k]; }
  return v;
});
function at(seconds, variables, out) {
  const x = seconds / meta.sliceSeconds, i = Math.floor(x), w = x - i, a = input[i], b = input[Math.ceil(x)];
  variables.forEach((v, k) => { const p = a[v], q = b[v], o = out[k]; for (let c = 0; c < n; c++) o[c] = p[c] + w * (q[c] - p[c]); });
}

let s = pair(), next = pair(), from = pair(), to = pair();
const f = pair(), fx = pair(), fy = pair(), e = make(), tagged = make();
const forcing = [fx[0], fy[0], fx[1], fy[1], make(), make()], [evap, precip] = forcing.slice(4);
const change = pair();
const steps = Math.floor((meta.end - meta.start) / dt);
const started = performance.now();
at(meta.end, [4, 5], from);
for (let step = 0; step < steps; step++) {
  const t = meta.end - step * dt;
  at(t - dt, [4, 5], to);
  at(t - dt / 2, [0, 1, 2, 3, 6, 7], forcing);
  const tagging = t >= meta.tagStart && t <= meta.tagEnd;
  for (let l = 0; l < 2; l++) {
    const u = fx[l], v = fy[l], w = from[l], frac = f[l], out = change[l], tr = s[l];
    for (let j = 0, c = 0; j < nlat; j++) for (let i = 0; i < nlon; i++, c++) {
      const x = u[c] * dy, y = v[c] * dx[j], ax = Math.abs(x), ay = Math.abs(y), sum = (ax + ay) * dt;
      const scale = Math.min(1, (0.5 * w[c] * area[j]) / sum); // sum = 0 gives Infinity: no limit
      u[c] = sum ? x * scale : 0; v[c] = sum ? y * scale : 0;
      frac[c] = Math.min(1, tr[c] / w[c]);
      out[c] = 0;
    }
    // Fluxes through the faces, turned around for backward tracking
    for (let j = 1; j < nlat - 1; j++) for (let i = 0; i < nlon - 1; i++) {
      const c = j * nlon + i, q = -0.5 * (u[c] + u[c + 1]), m = q > 0 ? q * frac[c] : q * frac[c + 1];
      out[c] -= m; out[c + 1] += m;
    }
    for (let j = 0; j < nlat - 1; j++) for (let i = 1; i < nlon - 1; i++) {
      const c = j * nlon + i, q = -0.5 * (v[c] + v[c + nlon]), m = q > 0 ? q * frac[c + nlon] : q * frac[c];
      out[c] += m; out[c + nlon] -= m;
    }
  }
  for (let j = 0, c = 0; j < nlat; j++) {
    const north = j ? nlon : 0, south = j < nlat - 1 ? nlon : 0, hy = north && south ? 0.5 : 1;
    for (let i = 0; i < nlon; i++, c++) {
      const west = i ? 1 : 0, east = i < nlon - 1 ? 1 : 0, hx = west && east ? 0.5 : 1;
      const div = (l) => (fx[l][c + east] - fx[l][c - west]) * hx - (fy[l][c + south] - fy[l][c - north]) * hy;
      const u1 = from[0][c], l1 = from[1][c], u0 = to[0][c], l0 = to[1][c];
      const um = (u0 + u1) / 2, lm = (l0 + l1) / 2, P = precip[c], E = evap[c], share = um / (um + lm);
      const ru = u1 - u0 + (dt * (div(0) + P * share)) / area[j];
      const rl = l1 - l0 + (dt * (div(1) + P * (1 - share) - E)) / area[j];
      const fz = rl - (l1 / (u1 + l1)) * (ru + rl);
      const down = (-Math.sign(fz) * Math.min(Math.abs(fz), Math.min(um, lm) / (kvf + 1)));
      const fu = f[0][c], fl = f[1][c];
      const exchange = (down >= 0 ? down * fu : down * fl) + kvf * Math.abs(down) * (fu - fl);
      const rain = tagging ? region[c] * P * dt : 0, found = E * fl * dt, part = u1 / (u1 + l1);
      let up = s[0][c] + (dt * change[0][c]) / area[j] - exchange + rain * part;
      let low = s[1][c] + (dt * change[1][c]) / area[j] + exchange + rain * (1 - part) - found;
      e[c] += found; tagged[c] += rain;
      if (!(west && east && north && south)) up = low = 0;
      if (up < 1e-20 && up > -1e-20) up = 0; // tiny numbers are slow (found by rust)
      if (low < 1e-20 && low > -1e-20) low = 0;
      const ou = Math.max(0, up - u0), ol = Math.max(0, low - l0);
      next[0][c] = Math.min(u0, Math.max(0, up - ou + ol));
      next[1][c] = Math.min(l0, Math.max(0, low - ol + ou));
    }
  }
  [s, next] = [next, s];
  [from, to] = [to, from];
}
console.log(`${steps} steps in ${((performance.now() - started) / 1000).toFixed(2)} s, plain JavaScript, one thread`);
const result = new Float32Array(4 * n);
[...s, e, tagged].forEach((v, k) => result.set(v, k * n));
writeFileSync(`${folder}/result.bin`, new Uint8Array(result.buffer));
