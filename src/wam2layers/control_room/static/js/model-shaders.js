// The WAM2layers tracking step, for the graphics card.
//
// This follows wam2layers/tracking (core.py, backtrack.py and forwardtrack.py), in the same
// order and in the same precision (32 bit). Forward and backward tracking are one shader:
//
//   "from" is the time where the step starts, "to" the time where it ends. Backward tracking
//   starts at the later time and turns all fluxes around.
//
// An image has a pixel for each grid cell, with north at row 0, like the arrays in Python.

const COMMON = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp sampler2DArray;

uniform sampler2DArray uFlux;   // input: fx_upper, fy_upper, fx_lower, fy_lower [kg/m/s]
uniform sampler2DArray uStore;  // input: s_upper, s_lower [kg/m2], evap, precip [kg/m2/s]
uniform sampler2D uGrid;        // for each row: cell area [m2], dx [m]
uniform float uDy;              // [m]
uniform float uDt;              // time step [s]
uniform bool uPeriodic;         // is the eastern edge connected to the western edge?

// A moment between two input times: their numbers, and how far we are between them
uniform ivec2 uFromSlices; uniform float uFromWeight;
uniform ivec2 uToSlices;   uniform float uToWeight;
uniform ivec2 uMidSlices;  uniform float uMidWeight;

vec4 between(sampler2DArray field, ivec2 slices, float weight, ivec2 cell) {
  vec4 a = texelFetch(field, ivec3(cell, slices.x), 0);
  vec4 b = texelFetch(field, ivec3(cell, slices.y), 0);
  return a + weight * (b - a);
}
`;

// Pass 1. Horizontal fluxes at the middle of the step, limited to what is available (CFL).
export const FLUXES = COMMON + `
out vec4 stable;  // fx_upper, fy_upper, fx_lower, fy_lower [kg/s]

vec2 limit(vec2 flux, float water) {
  vec2 size = abs(flux);
  float total = size.x + size.y;
  if (total == 0.) return vec2(0.);  // no wind: main divides by zero here
  return sign(flux) * min(size, 1. / 2. * size / total * water);
}

void main() {
  ivec2 cell = ivec2(gl_FragCoord.xy);
  vec2 grid = texelFetch(uGrid, ivec2(0, cell.y), 0).xy;
  vec4 flux = between(uFlux, uMidSlices, uMidWeight, cell) * vec4(uDy, grid.y, uDy, grid.y);
  vec2 water = between(uStore, uFromSlices, uFromWeight, cell).xy * grid.x;
  stable.xy = limit(flux.xy * uDt, water.x) / uDt;
  stable.zw = limit(flux.zw * uDt, water.y) / uDt;
}`;

// Pass 2. The step itself.
export const STEP = COMMON + `
uniform sampler2D uStable;   // result of pass 1
uniform sampler2D uTracked;  // state: tracked water upper, lower; losses, gains (accumulated) [kg/m2]
uniform sampler2D uFound;    // accumulated output, see below
uniform sampler2D uRegion;   // tagging region
uniform bool uTagging;       // are we in the tagging period?
uniform bool uBackward;
uniform bool uCorrectFz;     // correct the units of rain and evaporation in the vertical flux
uniform float uKvf;

layout(location = 0) out vec4 newTracked;
// Backward: e_track, 0, tagged_precip. Forward: p_track_lower, p_track_upper, tagged_evap.
// The last one is the vertical flux of this step, positive downward [kg/m2/s].
layout(location = 1) out vec4 newFound;

ivec2 size, cell;

ivec2 neighbour(int di, int dj) {
  ivec2 n = cell + ivec2(di, dj);
  if (uPeriodic) n.x = (n.x + size.x) % size.x;
  return n;
}
vec4 stable(ivec2 c) { return texelFetch(uStable, c, 0); }

// Tracked water as a fraction of all water, for the upper and the lower layer
vec2 fraction(ivec2 c) {
  vec2 water = between(uStore, uFromSlices, uFromWeight, c).xy;
  return min(texelFetch(uTracked, c, 0).xy / water, 1.);
}

// Difference between the neighbours, one-sided at the edges of the domain (np.gradient)
vec4 gradient(ivec2 low, ivec2 high, bool atLow, bool atHigh) {
  if (atLow) return stable(high) - stable(cell);
  if (atHigh) return stable(cell) - stable(low);
  return (stable(high) - stable(low)) / 2.;
}

// Vertical flux: what is needed to close the moisture balance of both layers. What remains
// is distributed in proportion to the water in the layers.
float verticalFlux(float area) {
  vec4 from = between(uStore, uFromSlices, uFromWeight, cell);
  vec4 to = between(uStore, uToSlices, uToWeight, cell);
  vec2 s0 = uBackward ? to.xy : from.xy;
  vec2 s1 = uBackward ? from.xy : to.xy;
  vec4 mid = between(uStore, uMidSlices, uMidWeight, cell);
  float evap = mid.z, precip = mid.w;

  vec4 ddx = gradient(neighbour(-1, 0), neighbour(1, 0),
                      !uPeriodic && cell.x == 0, !uPeriodic && cell.x == size.x - 1);
  vec4 ddy = gradient(cell - ivec2(0, 1), cell + ivec2(0, 1), cell.y == 0, cell.y == size.y - 1);
  vec2 divergence = ddx.xz - ddy.yw;  // rows go southward, hence the minus

  vec2 mean = (s1 + s0) / 2.;
  vec2 sources = precip * mean / (mean.x + mean.y) - vec2(0., evap);
  // Rain and evaporation are per m2 already, but main divides them by the area as well
  vec2 residual = (s1 - s0) + (uCorrectFz ? uDt * (divergence / area + sources)
                                          : uDt * (divergence + sources) / area);
  float fz = residual.y - s1.y / (s1.x + s1.y) * (residual.x + residual.y);

  float most = 1. / (uKvf + 1.) * min(mean.x, mean.y);
  return sign(fz) * min(abs(fz), most) / uDt;
}

// Flow into this cell from its four neighbours minus the flow out of it [kg/s], for both
// layers. Donor cell scheme: the water that crosses a face is that of the cell it comes from.
// The edge of the domain collects what flows into it, and nothing flows along the edge.
vec2 horizontal(vec2 here) {
  float turn = uBackward ? -1. : 1.;
  bool row = cell.y > 0 && cell.y < size.y - 1;
  bool column = uPeriodic || (cell.x > 0 && cell.x < size.x - 1);
  bool hasWest = row && (uPeriodic || cell.x > 0);
  bool hasEast = row && (uPeriodic || cell.x < size.x - 1);
  bool hasNorth = column && cell.y > 0;
  bool hasSouth = column && cell.y < size.y - 1;

  vec4 centre = stable(cell);
  vec2 x = vec2(0.), y = vec2(0.);
  if (hasWest) {
    ivec2 n = neighbour(-1, 0);
    vec2 u = turn * .5 * (stable(n).xz + centre.xz);
    x += u * mix(here, fraction(n), greaterThan(u, vec2(0.)));
  }
  if (hasEast) {
    ivec2 n = neighbour(1, 0);
    vec2 u = turn * .5 * (centre.xz + stable(n).xz);
    x -= u * mix(fraction(n), here, greaterThan(u, vec2(0.)));
  }
  if (hasSouth) {
    ivec2 n = neighbour(0, 1);
    vec2 v = turn * .5 * (centre.yw + stable(n).yw);
    y += v * mix(here, fraction(n), greaterThan(v, vec2(0.)));
  }
  if (hasNorth) {
    ivec2 n = neighbour(0, -1);
    vec2 v = turn * .5 * (stable(n).yw + centre.yw);
    y -= v * mix(fraction(n), here, greaterThan(v, vec2(0.)));
  }
  return x + y;
}

void main() {
  size = textureSize(uTracked, 0);
  cell = ivec2(gl_FragCoord.xy);
  float area = texelFetch(uGrid, ivec2(0, cell.y), 0).x;

  vec2 water = between(uStore, uFromSlices, uFromWeight, cell).xy;   // upper, lower
  vec2 waterTo = between(uStore, uToSlices, uToWeight, cell).xy;
  vec4 mid = between(uStore, uMidSlices, uMidWeight, cell);
  float evap = mid.z;
  vec2 precip = mid.w * water / (water.x + water.y);                 // from each layer

  vec4 tracked = texelFetch(uTracked, cell, 0);
  vec4 found = texelFetch(uFound, cell, 0);
  vec2 f = fraction(cell);
  float tag = uTagging ? texelFetch(uRegion, cell, 0).x : 0.;

  // Exchange between the layers: the net flux carries water from where it comes from, and
  // the dispersion mixes the layers on top of that
  float fz = verticalFlux(area);
  float down = uBackward ? -fz : fz;
  float exchange = (down >= 0. ? down * f.x : down * f.y) + uKvf * abs(down) * (f.x - f.y);

  vec2 change = horizontal(f) / area + vec2(-exchange, exchange);
  if (uBackward) {
    vec2 leaves = vec2(0., evap * f.y);            // evaporation goes back to the surface
    change += tag * precip - leaves;
    found.x += leaves.y * uDt;
    found.z += tag * mid.w * uDt;
  } else {
    vec2 leaves = precip * f;                      // rain takes the water out
    change += vec2(0., tag * evap) - leaves;
    found.xy += leaves.yx * uDt;
    found.z += tag * evap * uDt;
  }
  vec2 s = tracked.xy + uDt * change;

  // Water that reaches the edge leaves the domain
  float lost = 0.;
  bool edge = cell.y == 0 || cell.y == size.y - 1
    || (!uPeriodic && (cell.x == 0 || cell.x == size.x - 1));
  if (edge) {
    lost = s.x + s.y;
    s = vec2(0.);
  }

  // Tracked water can't be more than all water: move the excess to the other layer
  vec2 excess = max(s - waterTo, 0.);
  s = s - excess + excess.yx;

  // And it can't be negative
  vec2 gained = max(-s, 0.);
  s = max(s, 0.);

  // What still doesn't fit is lost
  vec2 surplus = max(s - waterTo, 0.);
  s = min(s, waterTo);

  newTracked = vec4(s, tracked.z + lost + surplus.x + surplus.y, tracked.w + gained.x + gained.y);
  newFound = vec4(found.xyz, fz);
}`;

// Sums and maxima of each row, for the water balance: four values for each of four columns.
// Columns 0 and 1: sums of the two images of the state. Columns 2 and 3: their maxima.
export const TOTALS = `#version 300 es
precision highp float;
precision highp sampler2D;
uniform sampler2D uTracked, uFound;
out vec4 total;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  int n = textureSize(uTracked, 0).x;
  total = vec4(0.);
  for (int i = 0; i < n; i++) {
    vec4 v = p.x % 2 == 0 ? texelFetch(uTracked, ivec2(i, p.y), 0) : texelFetch(uFound, ivec2(i, p.y), 0);
    total = p.x < 2 ? total + v : max(total, v);
  }
}`;
