// Colours, shared by the shaders, the legends and the chart. Both scales go from dark to
// light in one hue, so they also work for people who can't see some colours. Warm is always
// "found" (at the surface), blue is always "in the air".

export const RAMPS = {
  found: ["#3a1507", "#7c2c0c", "#c04c10", "#ec8322", "#ffc766", "#fff3d2"],
  air: ["#0c2747", "#13508c", "#2a80cc", "#67b3ec", "#b0dcfa", "#f3fbff"],
};
export const PARTS = { found: "#d95926", lower: "#256abf", upper: "#8fc0f5", lost: "#737d8c" };

// Small amounts matter, so the colour follows the square root of the amount
export const toColour = (value, max) => Math.sqrt(Math.min(1, Math.max(0, value / max)));
export const fromColour = (t, max) => t * t * max;

const parse = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

export function rampPixels(names, width = 256) {
  const pixels = new Uint8Array(names.length * width * 4);
  names.forEach((name, row) => {
    const stops = RAMPS[name].map(parse);
    for (let i = 0; i < width; i++) {
      const x = (i / (width - 1)) * (stops.length - 1);
      const k = Math.min(stops.length - 2, Math.floor(x));
      for (let c = 0; c < 3; c++)
        pixels[4 * (row * width + i) + c] = stops[k][c] + (x - k) * (stops[k + 1][c] - stops[k][c]);
      pixels[4 * (row * width + i) + 3] = 255;
    }
  });
  return pixels;
}

/** Round up to a number that looks good in a legend. */
export function niceMax(value) {
  if (!(value > 0)) return 1;
  const size = 10 ** Math.floor(Math.log10(value));
  return size * [1, 1.5, 2, 3, 4, 5, 6, 8, 10].find((n) => n * size >= value * 0.999);
}

export function format(value, digits = 2) {
  if (!Number.isFinite(value)) return "–";
  if (value === 0) return "0";
  if (Math.abs(value) >= 100) return value.toFixed(0);
  if (Math.abs(value) < 0.001) return value.toExponential(0);
  return String(Number(value.toPrecision(digits)));
}
