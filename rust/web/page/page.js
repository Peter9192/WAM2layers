// The page around the model: choose data, draw the map, and list the output.
// The model itself runs in worker.js.

const get = (id) => document.getElementById(id);
const worker = new Worker("worker.js", { type: "module" });
const coastline = await (await fetch("coastline.json")).json();

const DAY = { rhine: "2022-08-31", west_africa: "1979-07-01" };
const ERA5 = ["ml_q", "ml_u", "ml_v", "sp", "e", "tp"];
const EXAMPLES = {
  rhine: {
    config: "config_rhine.yaml",
    raw: ERA5.map((name) => `ERA5_${DAY.rhine}_${name}.nc`),
    other: ["region_rhine.nc"],
  },
  west_africa: {
    config: "config_west_africa.yaml",
    raw: [],
    other: ["region_lake_volta.nc", `${DAY.west_africa}_fluxes_storages.nc`],
  },
};

let grid = null; // latitude, longitude, mask, backward
let map = null; // time, tracked, air
let box = null; // the region that is being drawn: [west, south, east, north]

// Choose a case ------------------------------------------------------------------------------

async function choose() {
  const own = get("case").value === "own";
  get("own").hidden = !own;
  get("run").disabled = true;
  if (own) return say("Choose your files.");
  const example = EXAMPLES[get("case").value];
  get("preprocess").checked = example.raw.length > 0;
  get("preprocess").disabled = true;
  say("Loading the example...");
  const load = (name) => fetch(`examples/${name}`).then((response) => {
    if (!response.ok) throw new Error(`Can't load ${name}`);
    return response;
  });
  get("config").value = await (await load(example.config)).text();
  const files = [...example.raw, ...example.other].map(async (name) => (
    { name, bytes: new Uint8Array(await (await load(name)).arrayBuffer()) }
  ));
  worker.postMessage({ files: await Promise.all(files) });
  ready();
}

async function addOwnFiles() {
  get("preprocess").disabled = false;
  for (const file of get("files").files) {
    if (/\.ya?ml$/.test(file.name)) {
      get("config").value = await file.text();
    } else {
      say(`Reading ${file.name}...`);
      const bytes = new Uint8Array(await file.arrayBuffer());
      worker.postMessage({ files: [{ name: file.name, bytes }] }, [bytes.buffer]);
    }
  }
  get("preprocess").checked = ![...get("files").files].some((file) =>
    file.name.endsWith("_fluxes_storages.nc"));
  ready();
}

function ready() {
  get("run").disabled = false;
  say("Ready.");
}

function say(text, isError = false) {
  get("status").textContent = text;
  get("status").classList.toggle("error", isError);
}

// Run the model ------------------------------------------------------------------------------

function run() {
  get("run").disabled = true;
  get("output").replaceChildren();
  say("Reading...");
  worker.postMessage({ config: get("config").value, preprocess: get("preprocess").checked });
}

worker.onerror = (event) => say(`Error: ${event.message}`, true);
worker.onmessage = async ({ data }) => {
  if (data.status) say(data.status);
  if (data.error) {
    say(`Error: ${data.error}`, true);
    get("run").disabled = false;
  }
  if (data.grid) {
    grid = data.grid;
    map = box = null;
  }
  if (data.map) {
    map = data.map;
    say(`Tracking: ${map.time.replace("T", " ")}`);
    draw();
  }
  if (data.output) await listFile(data.output);
  if (data.done) {
    const { preprocess, track } = data.done;
    const first = preprocess ? `Preprocessing took ${preprocess.toFixed(2)} s, tracking` : "Tracking took";
    say(`Done. ${first} ${track.toFixed(2)} s.`);
    get("run").disabled = false;
  }
};

async function listFile({ name, summary, bytes }) {
  const row = get("output").insertRow();
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([bytes]));
  link.download = link.textContent = name;
  row.insertCell().append(link);
  row.insertCell().textContent = summary;
  const cell = row.insertCell();
  if (!crypto.subtle) return; // only available on https and localhost
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  cell.title = Array.from(hash, (byte) => byte.toString(16).padStart(2, "0")).join("");
  cell.className = "hash";
  cell.textContent = cell.title.slice(0, 12);
}

// The map ------------------------------------------------------------------------------------

const COLORS = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
const DARK_COLORS = ["#191919", "#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"];
const isDark = matchMedia("(prefers-color-scheme: dark)");
const style = (name) => getComputedStyle(document.documentElement).getPropertyValue(name);

/** Color for a number from 0 to 1, as [red, green, blue]. */
function color(fraction) {
  const colors = isDark.matches ? DARK_COLORS : COLORS;
  const position = Math.min(Math.max(fraction, 0), 1) * (colors.length - 1);
  const index = Math.min(Math.floor(position), colors.length - 2);
  const part = (hex, i) => parseInt(hex.slice(1 + 2 * i, 3 + 2 * i), 16);
  return [0, 1, 2].map((i) => {
    const [a, b] = [part(colors[index], i), part(colors[index + 1], i)];
    return a + (b - a) * (position - index);
  });
}

const canvas = get("canvas");
const context = canvas.getContext("2d");
const MARGIN = { left: 45, right: 5, top: 5, bottom: 25 };

/** Where longitudes and latitudes are on the canvas. Cells have their center at a coordinate. */
function projection() {
  const { latitude, longitude } = grid;
  const step = Math.abs(latitude[1] - latitude[0]);
  const [west, north] = [longitude[0] - step / 2, latitude[0] + step / 2];
  const width = canvas.width - MARGIN.left - MARGIN.right;
  const scale = width / (longitude.length * step);
  // A degree of longitude is shorter than a degree of latitude, except at the equator
  const middle = (latitude[0] + latitude.at(-1)) / 2;
  const scaleY = scale / Math.cos((middle * Math.PI) / 180);
  return {
    step, west, north, width,
    height: latitude.length * step * scaleY,
    x: (lon) => MARGIN.left + (lon - west) * scale,
    y: (lat) => MARGIN.top + (north - lat) * scaleY,
    lon: (x) => west + (x - MARGIN.left) / scale,
    lat: (y) => north - (y - MARGIN.top) / scaleY,
  };
}

function draw() {
  if (!map) return;
  const inTheAir = get("field").value === "air";
  const values = inTheAir ? map.air : map.tracked;
  const [ny, nx] = [grid.latitude.length, grid.longitude.length];
  const most = values.reduce((a, b) => Math.max(a, b), 0);

  const height = Math.round(projection().height + MARGIN.top + MARGIN.bottom);
  if (canvas.height !== height) canvas.height = height;
  const p = projection();
  context.clearRect(0, 0, canvas.width, canvas.height);

  // One pixel for each cell, and then enlarge
  const image = new ImageData(nx, ny);
  values.forEach((value, i) => image.data.set([...color(value / (most || 1)), 255], 4 * i));
  const small = new OffscreenCanvas(nx, ny);
  small.getContext("2d").putImageData(image, 0, 0);
  context.imageSmoothingEnabled = false;
  context.drawImage(small, MARGIN.left, MARGIN.top, p.width, p.height);

  context.save();
  context.beginPath();
  context.rect(MARGIN.left, MARGIN.top, p.width, p.height);
  context.clip();
  context.strokeStyle = style("--soft");
  context.lineWidth = 1;
  for (const line of coastline) {
    context.beginPath();
    for (const [lon, lat] of line) context.lineTo(p.x(lon), p.y(lat));
    context.stroke();
  }
  drawRegion(p);
  context.restore();
  drawAxes(p);

  const what = inTheAir ? "Tracked moisture in the air"
    : grid.backward ? "Evaporation that becomes tagged rain" : "Rain from tagged evaporation";
  const period = inTheAir ? "at" : grid.backward ? "from the end to" : "from the start to";
  get("title").textContent = `${what} [mm], ${period} ${map.time.replace("T", " ")}`;
  get("most").textContent = `${most.toPrecision(2)} mm`;
  const colors = get("colors").getContext("2d");
  for (let i = 0; i < 256; i++) {
    colors.fillStyle = `rgb(${color(i / 255).join(",")})`;
    colors.fillRect(i, 0, 1, 10);
  }
}

/** The outline of the cells that are tagged, or of the box that is being drawn. */
function drawRegion(p) {
  context.strokeStyle = style("--ink");
  context.lineWidth = 2;
  if (box) {
    const [west, south, east, north] = box;
    context.strokeRect(p.x(west), p.y(north), p.x(east) - p.x(west), p.y(south) - p.y(north));
    return;
  }
  const [ny, nx] = [grid.latitude.length, grid.longitude.length];
  const tagged = (j, i) => j >= 0 && i >= 0 && j < ny && i < nx && grid.mask[j * nx + i] > 0;
  const half = p.step / 2;
  context.beginPath();
  for (let j = 0; j <= ny; j++) {
    for (let i = 0; i <= nx; i++) {
      const [west, north] = [p.west + i * p.step, p.north - j * p.step];
      if (tagged(j, i) !== tagged(j - 1, i)) {
        context.moveTo(p.x(west), p.y(north));
        context.lineTo(p.x(west + 2 * half), p.y(north));
      }
      if (tagged(j, i) !== tagged(j, i - 1)) {
        context.moveTo(p.x(west), p.y(north));
        context.lineTo(p.x(west), p.y(north - 2 * half));
      }
    }
  }
  context.stroke();
}

function drawAxes(p) {
  context.fillStyle = style("--soft");
  context.font = "14px system-ui, sans-serif";
  const extent = grid.longitude.length * p.step;
  const every = [1, 2, 5, 10, 20, 30].find((degrees) => extent / degrees <= 10) ?? 60;
  context.textAlign = "center";
  context.textBaseline = "top";
  for (let lon = Math.ceil(p.west / every) * every; lon <= p.west + extent; lon += every) {
    if (p.x(lon) < canvas.width - 15) context.fillText(`${lon}°`, p.x(lon), MARGIN.top + p.height + 6);
  }
  context.textAlign = "right";
  context.textBaseline = "middle";
  const south = p.north - grid.latitude.length * p.step;
  for (let lat = Math.ceil(south / every) * every; lat <= p.north; lat += every) {
    context.fillText(`${lat}°`, MARGIN.left - 6, p.y(lat));
  }
}

// Point at the map ---------------------------------------------------------------------------

/** Longitude and latitude below the mouse, in steps of the grid. */
function position(event) {
  const size = canvas.getBoundingClientRect();
  const p = projection();
  const x = ((event.clientX - size.left) * canvas.width) / size.width;
  const y = ((event.clientY - size.top) * canvas.height) / size.height;
  const [i, j] = [Math.floor((p.lon(x) - p.west) / p.step), Math.floor((p.north - p.lat(y)) / p.step)];
  const inside = i >= 0 && j >= 0 && i < grid.longitude.length && j < grid.latitude.length;
  return inside ? { i, j, lon: grid.longitude[i], lat: grid.latitude[j] } : null;
}

let corner = null;
canvas.onpointerdown = (event) => {
  corner = map && !get("run").disabled ? position(event) : null;
  if (corner) canvas.setPointerCapture(event.pointerId);
};
canvas.onpointermove = (event) => {
  const here = map && position(event);
  const tooltip = get("tooltip");
  tooltip.hidden = !here;
  if (!here) return;
  const values = get("field").value === "air" ? map.air : map.tracked;
  const value = values[here.j * grid.longitude.length + here.i];
  tooltip.textContent = `${value.toPrecision(3)} mm at ${here.lat}° N, ${here.lon}° E`;
  const size = canvas.getBoundingClientRect();
  const x = event.clientX - size.left;
  tooltip.style.left = `${x > size.width / 2 ? x - tooltip.offsetWidth - 12 : x + 12}px`;
  tooltip.style.top = `${event.clientY - size.top + 12}px`;
  if (corner) {
    box = [Math.min(corner.lon, here.lon), Math.min(corner.lat, here.lat),
      Math.max(corner.lon, here.lon), Math.max(corner.lat, here.lat)];
    draw();
  }
};
canvas.onpointerleave = () => (get("tooltip").hidden = true);
canvas.onpointerup = () => {
  const drawn = box && corner;
  corner = null;
  if (!drawn || box[0] === box[2] || box[1] === box[3]) return;
  const line = `tagging_region: [${box.join(", ")}]`;
  get("config").value = get("config").value.replace(/^tagging_region:.*$/m, line);
  run();
};

get("case").onchange = () => choose().catch((error) => say(`Error: ${error.message}`, true));
get("files").onchange = addOwnFiles;
get("run").onclick = run;
get("field").onchange = draw;
isDark.onchange = draw;
await choose().then(run);
