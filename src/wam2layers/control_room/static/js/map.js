// Coastlines, lakes, rivers and borders (Natural Earth, public domain), painted on images
// that the globe uses as texture. Red: land. Green: coast and borders. Blue: lakes and rivers.

export async function loadMap() {
  return (await fetch("/map.json")).json();
}

/** Paint the part of the world between west and east, south and north (in degrees). */
export function paintMap(map, { west, east, south, north }, width, height, line) {
  const canvas = new OffscreenCanvas(width, height);
  const c = canvas.getContext("2d", { willReadFrequently: true });
  const sx = width / (east - west), sy = height / (north - south);
  c.fillStyle = "#000";
  c.fillRect(0, 0, width, height);
  c.lineJoin = "round";
  c.globalCompositeOperation = "lighter";

  // The domain can cross the date line, so also try one turn further
  const trace = (lines, turn) => {
    c.beginPath();
    for (const steps of lines) {
      let x = steps[0], y = steps[1];
      let [x0, x1, y0, y1] = [x, x, y, y];
      const path = [[x, y]];
      for (let i = 2; i < steps.length; i += 2) {
        x += steps[i]; y += steps[i + 1];
        path.push([x, y]);
        x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
      }
      if (x1 / 100 + turn < west || x0 / 100 + turn > east || y1 / 100 < south || y0 / 100 > north) continue;
      path.forEach(([px, py], i) =>
        c[i ? "lineTo" : "moveTo"]((px / 100 + turn - west) * sx, (north - py / 100) * sy));
    }
  };
  for (const turn of [-360, 0, 360]) {
    trace(map.land, turn);
    c.fillStyle = "#f00";
    c.fill("evenodd");
    c.strokeStyle = "#0f0"; c.lineWidth = line;
    c.stroke();
    trace(map.borders, turn);
    c.strokeStyle = "#005a00"; c.lineWidth = line;
    c.stroke();
    trace(map.lakes, turn);
    c.fillStyle = "#00f";
    c.fill("evenodd");
    trace(map.rivers, turn);
    c.strokeStyle = "#0000a0"; c.lineWidth = line;
    c.stroke();
  }
  return canvas;
}

export function mapTexture(gl, canvas, repeat, sharper = true) {
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, repeat ? gl.REPEAT : gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const sharp = sharper && gl.getExtension("EXT_texture_filter_anisotropic");
  if (sharp) gl.texParameteri(gl.TEXTURE_2D, sharp.TEXTURE_MAX_ANISOTROPY_EXT, 8);
  return texture;
}

/** Fraction of land in each grid cell, to split the result into sea and land. */
export function landFraction(map, meta) {
  const { nlat, nlon, lat0, dlat, lon0, dlon } = meta;
  const bounds = {
    west: lon0 - dlon / 2, east: lon0 + (nlon - 0.5) * dlon,
    north: lat0 - dlat / 2, south: lat0 + (nlat - 0.5) * dlat,
  };
  const fine = 8;
  const pixels = paintMap(map, bounds, nlon * fine, nlat * fine, 0.01)
    .getContext("2d").getImageData(0, 0, nlon * fine, nlat * fine).data;
  const land = new Float32Array(nlat * nlon);
  for (let y = 0; y < nlat * fine; y++)
    for (let x = 0; x < nlon * fine; x++)
      if (pixels[4 * (y * nlon * fine + x)] > 127)
        land[Math.floor(y / fine) * nlon + Math.floor(x / fine)] += 1 / fine ** 2;
  return land;
}
