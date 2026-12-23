// The timeline: where the tracked water is at each moment. Time always runs from left to
// right, so backward tracking fills the chart from the right.

import { format, niceMax, PARTS } from "./palette.js";

const BANDS = ["found", "lower", "upper", "lost"]; // from bottom to top

/** Water in Gt is km3. Small amounts are easier to read in million m3. */
export const unitFor = (gt) => (gt < 0.5 ? { name: "million m³", factor: 1000 } : { name: "km³", factor: 1 });

export class Chart {
  constructor(canvas) {
    this.canvas = canvas;
    this.left = 46;
    this.right = 10;
  }

  x(seconds) {
    const { start, end } = this.meta;
    return this.left + ((seconds - start) / (end - start)) * (this.canvas.clientWidth - this.left - this.right);
  }
  seconds(x) {
    const { start, end } = this.meta;
    const f = (x - this.left) / (this.canvas.clientWidth - this.left - this.right);
    return start + Math.min(1, Math.max(0, f)) * (end - start);
  }

  draw({ run, now, present, hover }) {
    const { canvas } = this;
    this.meta = run.input.meta;
    const { meta } = this;
    this.backward = run.backward;
    const ratio = Math.max(1, devicePixelRatio);
    const [w, h] = [canvas.clientWidth, canvas.clientHeight];
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
    }
    const c = canvas.getContext("2d");
    c.setTransform(ratio, 0, 0, ratio, 0, 0);
    c.clearRect(0, 0, w, h);
    c.font = "11px system-ui, sans-serif";
    const top = 8, bottom = h - 20;
    const balance = [...run.balance].sort((a, b) => a.seconds - b.seconds);
    const last = run.balance.at(-1);
    const total = last.tagged + last.gained;
    const unit = unitFor(total);
    const most = niceMax(total * unit.factor);
    const y = (v) => bottom - (v / most) * (bottom - top);

    // Tagging period
    c.fillStyle = "rgba(255, 219, 64, .10)";
    const [t0, t1] = [this.x(Math.max(meta.start, meta.tagStart)), this.x(Math.min(meta.end, meta.tagEnd))];
    c.fillRect(t0, top, t1 - t0, bottom - top);

    c.fillStyle = "rgba(255, 226, 110, .75)";
    c.textBaseline = "top";
    // On the side where the run starts, because there the chart is still empty
    c.textAlign = this.backward ? "right" : "left";
    if (t1 - t0 > 130) c.fillText(this.backward ? "tagged rain" : "tagged evaporation", this.backward ? t1 - 8 : t0 + 8, top + 4);

    // Axes
    c.strokeStyle = "rgba(150, 175, 205, .16)";
    c.fillStyle = "#8b9ab0";
    c.textAlign = "right";
    c.textBaseline = "middle";
    for (const f of [0, 0.5, 1]) {
      c.beginPath();
      c.moveTo(this.left, Math.round(y(f * most)) + 0.5);
      c.lineTo(w - this.right, Math.round(y(f * most)) + 0.5);
      c.stroke();
      c.fillText(format(f * most, 3), this.left - 6, y(f * most));
    }
    c.textAlign = "center";
    const days = (meta.end - meta.start) / 86400;
    const every = days > 3 ? 86400 : 6 * 3600;
    const [hh, mm] = meta.slices[0].slice(11).split(":").map(Number);
    const offset = hh * 3600 + mm * 60;
    for (let t = Math.ceil((meta.start + offset) / every) * every - offset; t <= meta.end; t += every) {
      const label = meta.slices[Math.round(t / meta.sliceSeconds)];
      const x = this.x(t);
      if (!label || x < this.left + 20 || x > w - 30) continue;
      c.fillRect(x, bottom, 1, 3);
      const atDay = every === 86400 || label.endsWith("00:00");
      c.fillText(atDay ? `${Number(label.slice(8, 10))} ${"Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ")[label.slice(5, 7) - 1]}` : label.slice(11), x, h - 7);
    }

    // Water balance, stacked
    if (balance.length > 1) {
      let floor = balance.map(() => 0);
      for (const band of BANDS) {
        const ceiling = balance.map((b, i) => floor[i] + b[band] * unit.factor);
        c.beginPath();
        balance.forEach((b, i) => c[i ? "lineTo" : "moveTo"](this.x(b.seconds), y(ceiling[i])));
        for (let i = balance.length - 1; i >= 0; i--) c.lineTo(this.x(balance[i].seconds), y(floor[i]));
        c.closePath();
        c.fillStyle = PARTS[band];
        c.fill();
        c.beginPath(); // a gap between the bands
        balance.forEach((b, i) => c[i ? "lineTo" : "moveTo"](this.x(b.seconds), y(ceiling[i])));
        c.strokeStyle = "#0b1220";
        c.lineWidth = 1.5;
        c.stroke();
        c.lineWidth = 1;
        floor = ceiling;
      }
    }
    c.save();
    c.translate(9, (top + bottom) / 2);
    c.rotate(-Math.PI / 2);
    c.fillStyle = "#8b9ab0";
    c.fillText(unit.name, 0, 0);
    c.restore();

    // Input that has been loaded
    const step = meta.sliceSeconds;
    c.fillStyle = "rgba(143, 192, 245, .5)";
    if (!present.every(Boolean)) present.forEach((p, i) => {
      if (p) c.fillRect(this.x(Math.max(meta.start, (i - 0.5) * step)), bottom + 1, this.x(Math.min(meta.end, (i + 0.5) * step)) - this.x(Math.max(meta.start, (i - 0.5) * step)) + 0.5, 2);
    });

    const line = (x, colour, width) => {
      c.fillStyle = colour;
      c.fillRect(Math.round(x - width / 2), top - 4, width, bottom - top + 4);
    };
    if (hover != null) line(this.x(hover), "rgba(232, 238, 245, .5)", 1);
    const x = this.x(now);
    line(x, "#fff", 2);
    c.fillStyle = "#fff";
    c.beginPath();
    c.arc(x, top - 2, 5, 0, 7);
    c.fill();
  }
}
