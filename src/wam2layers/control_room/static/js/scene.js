// Draws the globe, the layers, the wind and the rain.

import { createProgram, createTarget, createTexture } from "./gl.js";
import { mapTexture, paintMap } from "./map.js";
import { rampPixels } from "./palette.js";
import * as shaders from "./scene-shaders.js";

const RAD = Math.PI / 180;
const REGION = [1.0, 0.86, 0.25]; // yellow: the only thing with this colour
const HISTORY = 26;

export class Scene {
  constructor(gl, map, software) {
    this.gl = gl;
    this.map = map;
    this.software = software;
    // Less decoration when the processor has to draw it
    this.particleGrid = software ? [48, 32] : [128, 80];
    this.drops = software ? 2500 : 16000;
    const program = (v, f) => createProgram(gl, shaders[v], shaders[f]);
    this.fields = program("VERTEX_FULL", "FIELDS");
    this.sky = program("VERTEX_FULL", "SKY_FRAGMENT");
    this.globe = program("GLOBE_VERTEX", "GLOBE_FRAGMENT");
    this.sheet = program("SHEET_VERTEX", "SHEET_FRAGMENT");
    this.particleStep = program("VERTEX_FULL", "PARTICLE_STEP");
    this.trails = program("TRAIL_VERTEX", "TRAIL_FRAGMENT");
    this.rain = program("RAIN_VERTEX", "RAIN_FRAGMENT");
    this.nothing = gl.createVertexArray();

    this.ramps = createTexture(gl, gl.RGBA8, 256, 2, { filter: gl.LINEAR });
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 256, 2, gl.RGBA, gl.UNSIGNED_BYTE, rampPixels(["found", "air"]));
    const world = { west: -180, east: 180, south: -90, north: 90 };
    this.worldMap = mapTexture(gl, paintMap(map, world, 4096, 2048, 1.3), true, !software);

    const [w, h] = this.particleGrid;
    this.history = createTexture(gl, gl.RGBA32F, w, h, { layers: HISTORY });
    this.particles = [0, 1].map(() => createTexture(gl, gl.RGBA32F, w, h));
    this.particleTargets = [0, 1].map((i) => createTarget(gl, [this.particles[i]]));
    this.time = 0;
    this.perCase = [];
  }

  setCase(input) {
    const { gl } = this;
    const { meta } = input;
    for (const t of this.perCase) gl.deleteTexture(t);
    for (const t of this.targets ?? []) gl.deleteFramebuffer(t);
    this.input = input;
    const wrap = meta.periodic ? gl.REPEAT : gl.CLAMP_TO_EDGE;
    const image = () => createTexture(gl, gl.RGBA16F, meta.nlon, meta.nlat, { filter: gl.LINEAR, wrap });
    [this.water, this.wind, this.other] = [image(), image(), image()];
    this.target = createTarget(gl, [this.water, this.wind, this.other]);
    this.targets = [this.target];

    const width = meta.nlon * meta.dlon, height = meta.nlat * Math.abs(meta.dlat);
    this.centre = [(meta.lon0 + ((meta.nlon - 1) / 2) * meta.dlon) * RAD, (meta.lat0 + ((meta.nlat - 1) / 2) * meta.dlat) * RAD];
    this.origin = [meta.lon0 * RAD - this.centre[0], meta.lat0 * RAD, meta.dlon * RAD, meta.dlat * RAD];
    this.size = Math.max(height, width * Math.cos(this.centre[1])) * RAD;
    this.unit = Math.min(height * RAD * 1.6, this.size); // for heights above the surface

    // A detailed map of the domain and a bit around it
    const margin = Math.min(9, 0.9 * width);
    const [lon, lat] = this.centre.map((v) => v / RAD);
    const box = {
      west: lon - width / 2 - margin, east: lon + width / 2 + margin,
      south: Math.max(-90, lat - height / 2 - margin), north: Math.min(90, lat + height / 2 + margin),
    };
    const pixels = this.software ? 2048 : 4096;
    const detailHeight = Math.min(pixels, Math.round((pixels * (box.north - box.south)) / (box.east - box.west)));
    this.detailMap = mapTexture(gl, paintMap(this.map, box, pixels, detailHeight, pixels / 1700), false, !this.software);
    this.detail = [(box.west - lon) * RAD, box.south * RAD, (box.east - box.west) * RAD, (box.north - box.south) * RAD];
    this.perCase = [this.water, this.wind, this.other, this.detailMap];

    // Wind trails: about 7% of the domain long in a wind of 12 m/s
    const metres = this.size * 6.371e6;
    this.trailSeconds = (0.07 * metres) / 12;
    this.interval = this.trailSeconds / HISTORY;
    this.resetParticles();
  }

  resetParticles() {
    const { gl } = this;
    for (const t of this.particleTargets) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, t);
      gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
    }
    this.round = 0;
    this.head = 0;
    this.pending = 0;
    this.needTrails = true;
  }

  /** Show other moments with the same wind trails: make new ones with the wind of now. */
  jump() { this.needTrails = true; }

  /** Prepare the images of a model state at a model time. */
  updateFields(run, state, seconds, smooth) {
    const { gl, input } = this;
    const { meta } = input;
    const time = input.around(Math.min((input.count - 1) * meta.sliceSeconds, Math.max(0, seconds)));
    gl.bindVertexArray(this.nothing);
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    gl.viewport(0, 0, meta.nlon, meta.nlat);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.target);
    this.fields.use().set({
      uFlux: input.flux, uStore: input.store, uTracked: state.tracked, uFound: state.found,
      uRegion: run.regionTexture, uSlices: time.slices, uWeight: time.weight,
    });
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.region = run.regionTexture;
    const filter = smooth ? gl.LINEAR : gl.NEAREST;
    for (const t of [this.water, this.other]) {
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    }
  }

  /** Move the particles. `seconds` is model time, negative when it runs backward. */
  moveParticles(seconds) {
    if (this.needTrails) {
      const sign = this.input.meta.direction === "backward" ? -1 : 1;
      for (let i = 0; i < HISTORY + 1; i++) this._particleStep(sign * this.interval);
      this.needTrails = false;
      this.pending = 0;
    }
    this.pending += seconds;
    let count = 0;
    while (Math.abs(this.pending) >= this.interval && count++ < 8) {
      const sign = Math.sign(this.pending);
      this._particleStep(sign * this.interval);
      this.pending -= sign * this.interval;
    }
    if (count > 8) this.pending = 0;
  }

  _particleStep(seconds) {
    const { gl, input: { meta } } = this;
    const [from, to] = [this.round % 2, (this.round + 1) % 2];
    const [w, h] = this.particleGrid;
    this.round++;
    this.head = (this.head + 1) % HISTORY;
    gl.bindVertexArray(this.nothing);
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    gl.viewport(0, 0, w, h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.particleTargets[to]);
    gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, this.history, 0, this.head);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    const metre = 1 / 6.371e6;
    this.particleStep.use().set({
      uParticles: this.particles[from], uWind: this.wind, uOther: this.other,
      uGridSize: [meta.nlon, meta.nlat], uSeconds: seconds, uRound: this.round, uPeriodic: meta.periodic,
      uPerSecond: [meta.lat0 * RAD, meta.dlat * RAD, metre / (meta.dlon * RAD), metre / (meta.dlat * RAD)],
    });
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  /** Draw one image. `view` has the settings of the user, `scales` the ends of the legends. */
  draw(camera, view, scales, seconds) {
    const { gl, input: { meta } } = this;
    const { width, height } = gl.canvas;
    this.time += seconds;
    camera.aspect = width / height;
    camera.update();
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    gl.bindVertexArray(this.nothing);
    gl.clearColor(0, 0, 0, 1);
    gl.disable(gl.BLEND);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const world = {
      uMatrix: camera.matrix, uEast: camera.east, uNorth: camera.north, uUp: camera.up,
      uEye: camera.eye, uCentre: camera.centre, uFlat: camera.flat,
      uGridOrigin: this.origin, uGridSize: [meta.nlon, meta.nlat],
    };
    const images = {
      uWater: this.water, uOther: this.other, uWind: this.wind, uRamps: this.ramps,
      uRegion: this.region, uRegionColour: REGION,
    };

    this.sky.use().set({
      uEye: camera.eye, uForward: camera.forward, uRight: camera.right, uAbove: camera.above,
      uLens: [camera.aspect / camera.focal, 1 / camera.focal], uResolution: [width, height],
      uShift: camera.shift, uFlat: camera.flat,
    });
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    const mesh = this.software ? [96, 48] : [180, 90];
    this.globe.use().set({
      ...world, ...images, uMesh: mesh, uWorldMap: this.worldMap, uDetailMap: this.detailMap, uDetail: this.detail,
      uMaxFound: scales.found, uShowFound: view.found ? 1 : 0, uShowRain: view.rain ? 1 : 0,
      uShowAll: view.all ? 1 : 0, uGraticule: 1, uMaxAir: scales.air,
      uShadow: view.air ? [view.layer !== "lower" ? 1 : 0, view.layer !== "upper" ? 1 : 0] : [0, 0], uBrush: view.brush ?? [0, 0, 0, 0],
    });
    gl.drawArrays(gl.TRIANGLES, 0, mesh[0] * mesh[1] * 6);

    // Blending with colours that are multiplied by their opacity already
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const lift = this.unit * view.lift;
    const bases = { lower: 0.015 * this.unit + 0.02 * lift, upper: 0.02 * this.unit + 0.20 * lift };
    const relief = this.unit * 0.10;
    const height3d = { uMaxAir: scales.air, uRelief: relief };

    if (view.rainDrops) {
      gl.depthMask(false);
      this.rain.use().set({
        ...world, ...images, uTime: this.time, uTop: bases.upper, uWidth: this.pixels(0.75), uPixel: [2 / width, 2 / height],
      });
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, this.drops);
    }
    if (view.air) {
      gl.depthMask(true);
      const fine = this.software ? 1 : 2;
      const sheetMesh = [Math.min(200 * fine, fine * (meta.nlon - 1)), Math.min(150 * fine, fine * (meta.nlat - 1))];
      const flip = [Math.sin(camera.bearing) > 0 ? 1 : 0, Math.cos(camera.bearing) < 0 ? 1 : 0];
      for (const layer of ["lower", "upper"]) {
        if (view.layer !== "both" && view.layer !== layer) continue;
        this.sheet.use().set({
          ...world, ...images, ...height3d, uMesh: sheetMesh, uFlip: flip,
          uBase: bases[layer], uLayers: layer === "upper" ? [1, 0] : [0, 1],
          uOpacity: view.layer === "both" ? (layer === "upper" ? 0.72 : 0.85) : 0.92,
        });
        gl.drawArrays(gl.TRIANGLES, 0, sheetMesh[0] * sheetMesh[1] * 6);
      }
    }
    if (view.wind) {
      gl.depthMask(false);
      this.trails.use().set({
        ...world, ...images, ...height3d, uHistory: this.history, uHead: this.head, uLength: HISTORY,
        uFraction: Math.min(1, Math.abs(this.pending) / this.interval),
        uShowLayers: [view.layer !== "lower" ? 1 : 0, view.layer !== "upper" ? 1 : 0],
        uBases: [bases.upper, bases.lower], uWidth: this.pixels(0.75), uPixel: [2 / width, 2 / height],
      });
      gl.drawArraysInstanced(gl.TRIANGLES, 0, (HISTORY - 3) * 6, this.particleGrid[0] * this.particleGrid[1]);
    }
    // Once more the outline of the region, on top of everything
    gl.disable(gl.DEPTH_TEST);
    this.globe.use().set({ ...images, uWorldMap: this.worldMap, uDetailMap: this.detailMap, uOnlyOutline: true });
    gl.drawArrays(gl.TRIANGLES, 0, mesh[0] * mesh[1] * 6);
    this.globe.set({ uOnlyOutline: false });
    gl.depthMask(true);
    gl.disable(gl.BLEND);
  }

  /** What is shown in one grid cell. */
  readCell(i, j) {
    const { gl } = this;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.target);
    const [water, wind, other] = [0, 1, 2].map((n) => {
      const values = new Float32Array(4);
      gl.readBuffer(gl.COLOR_ATTACHMENT0 + n);
      gl.readPixels(i, j, 1, 1, gl.RGBA, gl.FLOAT, values);
      return values;
    });
    gl.readBuffer(gl.COLOR_ATTACHMENT0);
    return { water, wind, other };
  }

  pixels(size) { return size * Math.max(1, this.gl.canvas.height / Math.max(1, this.gl.canvas.clientHeight)); }
}
