// The page of the control centre: controls, and a map drawn with MapLibre.
//
// The server sends each field as raw float32 values on the model grid. Here they get
// colours and are placed on the map as images. Ideas from the movies in WAM2layers PR
// #201: the background is grey, and the tracked moisture and its sources are drawn on
// top with colours that fade to transparent at zero, so that all three show at once;
// colour scales don't follow each frame, or the colours would flicker.

const $ = (id) => document.getElementById(id);
let info, map, playing = null;
const scales = {}; // the largest value so far of each field, for its colour scale

// Colour maps, as stops from 0 to 1 with [r, g, b, alpha]
const COLORMAPS = {
  greys: [[0, [250, 250, 250, 255]], [1, [70, 70, 70, 255]]],
  diverging: [[0, [84, 39, 136, 255]], [0.5, [247, 247, 247, 255]], [1, [179, 88, 6, 255]]],
  blues: [[0, [198, 219, 239, 0]], [0.25, [107, 174, 214, 170]], [1, [8, 48, 107, 255]]],
  pinks: [[0, [252, 197, 192, 0]], [0.25, [247, 104, 161, 190]], [1, [73, 0, 106, 255]]],
};
const LUT = Object.fromEntries(Object.entries(COLORMAPS).map(([k, stops]) => [k, lookup(stops)]));

function lookup(stops) {
  const lut = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0;
    while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
    const [t0, c0] = stops[k], [t1, c1] = stops[k + 1];
    const w = (t - t0) / (t1 - t0);
    for (let c = 0; c < 4; c++) lut[i * 4 + c] = c0[c] + w * (c1[c] - c0[c]);
  }
  return lut;
}

// The three images on the map, from bottom to top
// The images on the map, from bottom to top: the sources are at the surface, and the
// tracked moisture in the atmosphere above them
const RASTERS = {
  base: { colormap: "greys" },
  sources: { colormap: "pinks" },
  track: { colormap: "blues" },
};

async function api(path, body) {
  const options = { method: path.startsWith("info") || path.startsWith("status") ? "GET" : "POST" };
  if (body) options.body = JSON.stringify(body);
  const response = await fetch("api/" + path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  $("error").textContent = "";
  return result;
}

async function field(name, layer) {
  const response = await fetch(`api/field?name=${name}&layer=${layer}`);
  if (!response.ok) throw new Error((await response.json()).error);
  return new Float32Array(await response.arrayBuffer());
}

// What each raster shows now: [field name, layer], or null
function shown() {
  const base = $("base").value;
  const layered = base && info.fields[base].layered;
  $("base-layer").style.visibility = layered ? "visible" : "hidden";
  return {
    base: base ? [base, layered ? $("base-layer").value : "sum"] : null,
    track: $("show-track").checked ? ["s_track", $("track-layer").value] : null,
    sources: $("show-sources").checked ? ["sources", "sum"] : null,
  };
}

// The fields on the map now, for the values under the mouse
const current = {};

async function draw() {
  const legends = [];
  for (const [id, what] of Object.entries(shown())) {
    map.setLayoutProperty(id, "visibility", what ? "visible" : "none");
    delete current[id];
    if (!what) continue;
    const [name, layer] = what;
    const values = await field(name, layer);
    const key = name + layer;
    const diverging = name === "fx" || name === "fy";
    scales[key] = Math.max(scales[key] || 0, largest(values));
    current[id] = { name, layer, values };
    const colormap = diverging ? "diverging" : RASTERS[id].colormap;
    paint(id, values, scales[key], colormap, diverging);
    legends.push(legend(name, layer, scales[key], colormap, diverging));
  }
  $("legends").replaceChildren(...legends);
  if (lastHover) hover(lastHover); // the values under the mouse changed too
}

// A robust maximum: the 99.9th percentile of the absolute values that aren't zero,
// so that one extreme cell doesn't make everything else pale
function largest(values) {
  const nonzero = Array.from(values, Math.abs).filter((v) => v > 0).sort((a, b) => a - b);
  return nonzero.length ? nonzero[Math.floor(0.999 * (nonzero.length - 1))] : 1e-12;
}

// MapLibre stretches an image linearly in the Web Mercator projection, but the rows
// of the model grid are equally spaced in latitude. So each row of the image takes
// the grid row at its latitude in Mercator; rows near the poles get repeated.
let rowOf, canvasHeight;
function mercator(lat) { return Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360)); }
function setupRows() {
  const lat = info.latitude, [, south, , north] = info.domain;
  canvasHeight = 4 * lat.length;
  rowOf = new Int32Array(canvasHeight);
  const top = mercator(north), bottom = mercator(south);
  for (let y = 0; y < canvasHeight; y++) {
    const m = top + ((y + 0.5) / canvasHeight) * (bottom - top);
    const latitude = (2 * Math.atan(Math.exp(m)) - Math.PI / 2) * 180 / Math.PI;
    const i = Math.round((latitude - lat[0]) / (lat[1] - lat[0]));
    rowOf[y] = Math.min(lat.length - 1, Math.max(0, i));
  }
}

const canvases = {};
function paint(id, values, vmax, colormap, diverging) {
  const N = info.longitude.length;
  const canvas = (canvases[id] ||= Object.assign(document.createElement("canvas"), { width: N, height: canvasHeight }));
  const context = canvas.getContext("2d");
  const image = context.createImageData(N, canvasHeight);
  const lut = LUT[colormap];
  for (let y = 0; y < canvasHeight; y++) {
    const row = rowOf[y] * N;
    for (let x = 0; x < N; x++) {
      let t = diverging ? 0.5 + values[row + x] / (2 * vmax) : values[row + x] / vmax;
      const k = Math.round(255 * Math.min(1, Math.max(0, t))) * 4;
      image.data.set(lut.subarray(k, k + 4), (y * N + x) * 4);
    }
  }
  context.putImageData(image, 0, 0);
  map.getSource(id).updateImage({ url: canvas.toDataURL(), coordinates: corners() });
}

function corners() {
  const [west, south, east, north] = info.domain;
  return [[west, north], [east, north], [east, south], [west, south]];
}

const LAYERS = { sum: "both layers", 0: "lower layer", 1: "upper layer" };
function label(name, layer) {
  const field = info.fields[name];
  return field.label + (field.layered ? `, ${LAYERS[layer]}` : "");
}

function legend(name, layer, vmax, colormap, diverging) {
  const div = document.createElement("div");
  div.className = "legend";
  const canvas = document.createElement("canvas");
  canvas.width = 256; canvas.height = 1;
  const image = canvas.getContext("2d").createImageData(256, 1);
  image.data.set(LUT[colormap]);
  canvas.getContext("2d").putImageData(image, 0, 0);
  const low = diverging ? (-vmax).toPrecision(2) : "0";
  div.innerHTML = `<div>${label(name, layer)}</div>`;
  div.append(canvas);
  div.insertAdjacentHTML("beforeend",
    `<div class="scale"><span>${low}</span><span>${vmax.toPrecision(2)} ${info.fields[name].unit}</span></div>`);
  return div;
}

let lastHover;
function hover(event) {
  lastHover = event;
  const { lng, lat } = event.lngLat, la = info.latitude, lo = info.longitude;
  const i = Math.round((lat - la[0]) / (la[1] - la[0])), j = Math.round((lng - lo[0]) / (lo[1] - lo[0]));
  if (i < 0 || j < 0 || i >= la.length || j >= lo.length) { $("hover").textContent = ""; return; }
  const lines = [`${la[i].toFixed(2)}° N, ${lo[j].toFixed(2)}° E`];
  for (const { name, layer, values } of Object.values(current)) {
    lines.push(`${label(name, layer)}: ${values[i * lo.length + j].toPrecision(3)} ${info.fields[name].unit}`);
  }
  $("hover").innerHTML = lines.join("<br>");
}

async function show(status) {
  $("time").textContent = status.time + (status.finished ? " (end)" : "");
  $("where").textContent = `step ${status.step}; back to step ${status.oldest} is possible`
    + (status.tagging ? "; tagging now" : "");
  const t = status.totals;
  const rows = Object.entries(t).map(([k, v]) => `<tr><td>${k}</td><td class="num">${v.toFixed(4)}</td></tr>`);
  const rest = t.tagged - t["in the atmosphere"] - t["sources found"] - t.losses + t.gains;
  rows.push(`<tr><td><i>tagged − atmosphere − sources − losses + gains</i></td><td class="num">${rest.toExponential(1)}</td></tr>`);
  $("totals").innerHTML = rows.join("");
  await draw();
}

async function act(path) {
  try { await show(await api(path)); } catch (error) { $("error").textContent = error.message; }
}

async function play(direction) {
  if (playing === direction) { playing = null; return buttons(); }
  playing = direction; buttons();
  try {
    while (playing === direction) {
      const status = await api(`${direction === "play" ? "step" : "back"}?n=${$("n").value}`);
      await show(status);
      if (direction === "play" ? status.finished : status.step === status.oldest) break;
      await new Promise(requestAnimationFrame);
    }
  } catch (error) { $("error").textContent = error.message; }
  if (playing === direction) playing = null;
  buttons();
}

function buttons() {
  $("play").textContent = playing === "play" ? "Pause" : "Play ▶▶";
  $("playback").textContent = playing === "playback" ? "Pause" : "◀◀ Play back";
  $("play").classList.toggle("on", playing === "play");
  $("playback").classList.toggle("on", playing === "playback");
}

function settingsForm() {
  const rows = Object.entries(info.settings).map(([name, kind]) => {
    const value = info.config[name];
    const input = Array.isArray(kind)
      ? `<select id="set-${name}">${kind.map((o) => `<option ${o === value ? "selected" : ""}>${o}</option>`).join("")}</select>`
      : `<input id="set-${name}" type="number" step="any" value="${value}">`;
    return `<div class="row">${name} ${input}</div>`;
  });
  $("settings").innerHTML = rows.join("");
  $("config").innerHTML = Object.entries(info.config)
    .map(([k, v]) => `<tr><td>${k}</td><td>${JSON.stringify(v)}</td></tr>`).join("");
}

async function restart() {
  playing = null;
  const settings = Object.fromEntries(Object.keys(info.settings).map((name) => [name, $(`set-${name}`).value]));
  try {
    const status = await api("restart", settings);
    info = await api("info");
    settingsForm();
    await show(status);
  } catch (error) { $("error").textContent = error.message; }
}

function zoom(bounds) { map.fitBounds([[bounds[0], bounds[1]], [bounds[2], bounds[3]]], { padding: 40 }); }

function regionBounds() {
  const points = info.region.geometry.coordinates.flat();
  const lons = points.map((p) => p[0]), lats = points.map((p) => p[1]);
  return [Math.min(...lons), Math.min(...lats), Math.max(...lons), Math.max(...lats)];
}

async function start() {
  info = await api("info");
  setupRows();
  $("sources-label").textContent = info.fields.sources.label;
  const names = ["", "s", "fx", "fy", "precip", "evap", "tagged", "losses", "gains"];
  $("base").innerHTML = names
    .map((n) => `<option value="${n}">${n ? info.fields[n].label : "nothing"}</option>`).join("");
  $("base").value = "s";
  settingsForm();

  const [west, south, east, north] = info.domain;
  map = new maplibregl.Map({
    container: "map",
    style: { version: 8, sources: {}, layers: [{ id: "bg", type: "background", paint: { "background-color": "#e4e9ec" } }] },
    bounds: [[west, south], [east, north]],
    fitBoundsOptions: { padding: 20 },
    renderWorldCopies: false,
    attributionControl: false,
  });
  map.addControl(new maplibregl.NavigationControl({ showCompass: false }));
  map.addControl(new maplibregl.ScaleControl());
  map.on("load", async () => {
    const empty = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";
    const paint = { "raster-resampling": "nearest", "raster-fade-duration": 0 };
    const coastlines = await (await fetch("api/coastlines")).json();
    map.addSource("coastlines", { type: "geojson", data: coastlines });
    map.addSource("region", { type: "geojson", data: info.region });
    for (const id of Object.keys(RASTERS)) {
      map.addSource(id, { type: "image", url: empty, coordinates: corners() });
      map.addLayer({ id, type: "raster", source: id, paint });
      if (id === "base") {
        map.addLayer({ id: "coastlines", type: "line", source: "coastlines",
          paint: { "line-color": "#333", "line-width": ["match", ["get", "kind"], "coastline", 1, 0.5] } });
      }
    }
    map.addLayer({ id: "region", type: "line", source: "region", paint: { "line-color": "#d00", "line-width": 2 } });
    map.addSource("domain", { type: "geojson", data: { type: "Feature", properties: {}, geometry: { type: "LineString",
      coordinates: [...corners(), corners()[0]] } } });
    map.addLayer({ id: "domain", type: "line", source: "domain", paint: { "line-color": "#666", "line-dasharray": [2, 2] } });
    map.on("mousemove", hover);
    await act("status");
  });

  $("step").onclick = () => { playing = null; act(`step?n=${$("n").value}`); };
  $("back").onclick = () => { playing = null; act(`back?n=${$("n").value}`); };
  $("reset").onclick = () => { playing = null; act("reset"); };
  $("play").onclick = () => play("play");
  $("playback").onclick = () => play("playback");
  $("restart").onclick = restart;
  $("rescale").onclick = () => { for (const k in scales) delete scales[k]; draw(); };
  $("zoom-region").onclick = () => zoom(regionBounds());
  $("zoom-domain").onclick = () => zoom(info.domain);
  $("show-region").onchange = () => map.setLayoutProperty("region", "visibility", $("show-region").checked ? "visible" : "none");
  for (const id of ["base", "base-layer", "show-track", "track-layer", "show-sources"]) $(id).onchange = draw;
}

start().catch((error) => { $("error").textContent = error.message; });
