// The camera looks at a point on the surface. The world is a sphere with radius 1, which can
// be rolled out to a flat map around the centre of the domain. All positions are given as
// [longitude relative to that centre, latitude], in radians.

const add = (a, b, s = 1) => a.map((v, i) => v + s * b[i]);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const n = Math.hypot(...a); return a.map((v) => v / n); };
const mix = (a, b, t) => a.map((v, i) => v + t * (b[i] - v));
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const wrap = (x) => x - 2 * Math.PI * Math.round(x / (2 * Math.PI));

export class Camera {
  constructor(centre) {
    this.setCentre(centre);
    this.flat = 0; // 0: globe, 1: map
    this.fov = 0.55;
    this.aspect = 1;
    this.shift = [0, 0]; // move the centre of the image, to make room for panels
    Object.assign(this, { x: 0, y: centre[1], distance: 3, tilt: 0.6, bearing: 0 });
  }

  setCentre([lon, lat]) {
    this.centre = [lon, lat];
    this.east = [-Math.sin(lon), Math.cos(lon), 0];
    this.north = [-Math.sin(lat) * Math.cos(lon), -Math.sin(lat) * Math.sin(lon), Math.cos(lat)];
    this.up = cross(this.east, this.north);
  }

  /** Position in 3D, like `place` in the shaders. */
  place([x, y], height = 0) {
    const lon = this.centre[0] + x;
    const direction = [Math.cos(y) * Math.cos(lon), Math.cos(y) * Math.sin(lon), Math.sin(y)];
    const plane = add(add(this.up.map((v) => v * (1 + height)), this.east, x * Math.cos(this.centre[1])),
      this.north, y - this.centre[1]);
    return mix(direction.map((v) => v * (1 + height)), plane, this.flat);
  }

  update() {
    this.y = clamp(this.y, -1.5, 1.5);
    this.x = this.flat > 0.5 ? clamp(this.x, -Math.PI, Math.PI) : wrap(this.x);
    const p = [this.x, this.y], e = 1e-3;
    const target = this.place(p);
    const north = unit(add(this.place([p[0], p[1] + e]), this.place([p[0], p[1] - e]), -1));
    const east = unit(add(this.place([p[0] + e, p[1]]), this.place([p[0] - e, p[1]]), -1));
    const up = unit(cross(east, north));
    // Far away, look straight down to see a whole globe
    const tilt = this.tilt * clamp((3.4 - this.distance) / 2, this.flat, 1);
    const ahead = add(north.map((v) => v * Math.cos(this.bearing)), east, Math.sin(this.bearing));
    const back = add(up.map((v) => v * Math.cos(tilt)), ahead, -Math.sin(tilt));
    this.eye = add(target, back, this.distance);
    this.forward = back.map((v) => -v);
    this.right = unit(cross(this.forward, add(up.map((v) => v * Math.sin(tilt)), ahead, Math.cos(tilt))));
    this.above = cross(this.right, this.forward);

    const { right: r, above: a, eye } = this, b = back;
    const view = [r[0], a[0], b[0], 0, r[1], a[1], b[1], 0, r[2], a[2], b[2], 0, -dot(r, eye), -dot(a, eye), -dot(b, eye), 1];
    this.focal = 1 / Math.tan(this.fov / 2);
    const near = Math.max(0.002, this.distance * 0.05), far = this.distance + 8;
    const f = this.focal;
    const projection = [f / this.aspect, 0, 0, 0, 0, f, 0, 0, -this.shift[0], -this.shift[1], -(far + near) / (far - near), -1, 0, 0, (-2 * far * near) / (far - near), 0];
    this.matrix = new Float32Array(16);
    for (let c = 0; c < 4; c++)
      for (let row = 0; row < 4; row++)
        for (let k = 0; k < 4; k++) this.matrix[4 * c + row] += projection[4 * k + row] * view[4 * c + k];
  }

  /** Direction from the eye through a point of the image (from -1 to 1). */
  ray([sx, sy]) {
    const x = ((sx - this.shift[0]) * this.aspect) / this.focal, y = (sy - this.shift[1]) / this.focal;
    return unit(add(add(this.forward, this.right, x), this.above, y));
  }

  /** The place on the surface at a point of the image, or null when that is in space. */
  pick(point) {
    const d = this.ray(point), o = this.eye;
    if (this.flat > 0.5) {
      const t = (1 - dot(o, this.up)) / dot(d, this.up);
      if (t < 0) return null;
      const p = add(o, d, t);
      const at = [dot(p, this.east) / Math.cos(this.centre[1]), dot(p, this.north) + this.centre[1]];
      return Math.abs(at[0]) <= Math.PI && Math.abs(at[1]) <= Math.PI / 2 ? at : null;
    }
    const b = dot(o, d), root = b * b - dot(o, o) + 1;
    if (root < 0) return null;
    const p = add(o, d, -b - Math.sqrt(root));
    return [wrap(Math.atan2(p[1], p[0]) - this.centre[0]), Math.asin(clamp(p[2], -1, 1))];
  }

  /** Where a place ends up in the image (from -1 to 1), or null if it's behind the globe. */
  project(place, height = 0) {
    const p = this.place(place, height), m = this.matrix;
    if (this.flat < 0.5 && dot(p, add(this.eye, p, -1)) < 0) return null;
    const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    return [0, 1].map((i) => (m[i] * p[0] + m[4 + i] * p[1] + m[8 + i] * p[2] + m[12 + i]) / w);
  }

  /** Move so that `place` ends up at a point of the image: grab the globe. */
  drag(place, point) {
    for (let i = 0; i < 3; i++) {
      const now = this.pick(point);
      if (!now) return;
      const dx = this.flat > 0.5 ? place[0] - now[0] : wrap(place[0] - now[0]);
      this.x += clamp(dx, -0.3, 0.3);
      this.y += clamp(place[1] - now[1], -0.3, 0.3);
      this.update();
    }
  }
}
