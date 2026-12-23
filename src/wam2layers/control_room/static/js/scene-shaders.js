// Everything you see. The model doesn't depend on anything in this file.

import { VERTEX_FULL } from "./gl.js";
export { VERTEX_FULL };

const HEAD = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp sampler2DArray;
`;

// Turn the model state and input into images that can be interpolated for display
export const FIELDS = HEAD + `
uniform sampler2DArray uFlux, uStore;
uniform sampler2D uTracked, uFound, uRegion;
uniform ivec2 uSlices; uniform float uWeight;
layout(location = 0) out vec4 water;  // tracked upper, lower [mm]; found [mm]; rain [mm/h]
layout(location = 1) out vec4 wind;   // eastward, northward in the upper and the lower layer [m/s]
layout(location = 2) out vec4 other;  // region; all water [mm]; evaporation [mm/h]; tracked fraction
vec4 between(sampler2DArray field, ivec2 cell) {
  return mix(texelFetch(field, ivec3(cell, uSlices.x), 0), texelFetch(field, ivec3(cell, uSlices.y), 0), uWeight);
}
void main() {
  ivec2 cell = ivec2(gl_FragCoord.xy);
  vec4 store = between(uStore, cell);
  vec4 found = texelFetch(uFound, cell, 0);
  vec2 tracked = texelFetch(uTracked, cell, 0).xy;
  water = vec4(tracked, found.x + found.y, store.w * 3600.);
  wind = between(uFlux, cell) / store.xxyy;
  other = vec4(texelFetch(uRegion, cell, 0).x, store.x + store.y, store.z * 3600.,
               (tracked.x + tracked.y) / (store.x + store.y));
}`;

// Where things are. A place is (longitude relative to the centre, latitude) in radians.
const WORLD = `
uniform mat4 uMatrix;
uniform vec3 uEast, uNorth, uUp, uEye;
uniform vec2 uCentre;
uniform float uFlat;
uniform vec4 uGridOrigin;  // place of the first cell, and the size of a cell
uniform vec2 uGridSize;    // number of cells

vec3 upAt(vec2 p) {
  float lon = uCentre.x + p.x;
  vec3 up = vec3(cos(p.y) * cos(lon), cos(p.y) * sin(lon), sin(p.y));
  return normalize(mix(up, uUp, uFlat));
}
vec3 place(vec2 p, float height) {
  float lon = uCentre.x + p.x;
  vec3 up = vec3(cos(p.y) * cos(lon), cos(p.y) * sin(lon), sin(p.y));
  vec3 plane = uUp * (1. + height) + uEast * p.x * cos(uCentre.y) + uNorth * (p.y - uCentre.y);
  return mix(up * (1. + height), plane, uFlat);
}
vec2 cellToPlace(vec2 cell) { return uGridOrigin.xy + cell * uGridOrigin.zw; }
vec2 placeToCell(vec2 p) { return (p - uGridOrigin.xy) / uGridOrigin.zw; }
vec2 cellToImage(vec2 cell) { return (cell + .5) / uGridSize; }
`;

const COLOUR = `
uniform sampler2D uRamps;  // row 0: found, row 1: air
vec3 ramp(float t, float row) { return texture(uRamps, vec2(mix(.002, .998, t), (row + .5) / 2.)).rgb; }
float scale(float value, float most) { return sqrt(clamp(value / most, 0., 1.)); }
`;

// The surface: map, what has been found there, rain, and the region
export const GLOBE_VERTEX = HEAD + WORLD + `
uniform ivec2 uMesh;
out vec2 vPlace; out vec3 vPosition; out vec3 vUp;
void main() {
  // Two triangles for each square of the mesh
  int square = gl_VertexID / 6, corner = gl_VertexID % 6;
  ivec2 at = ivec2(square % uMesh.x, square / uMesh.x)
    + ivec2(corner == 1 || corner == 2 || corner == 4 ? 1 : 0, corner == 2 || corner == 4 || corner == 5 ? 1 : 0);
  vec2 f = vec2(at) / vec2(uMesh);
  vPlace = vec2(mix(-3.14159265, 3.14159265, f.x), mix(-1.5707963, 1.5707963, f.y));
  vPosition = place(vPlace, 0.);
  vUp = upAt(vPlace);
  gl_Position = uMatrix * vec4(vPosition, 1.);
}`;

export const GLOBE_FRAGMENT = HEAD + WORLD + COLOUR + `
in vec2 vPlace; in vec3 vPosition; in vec3 vUp;
uniform sampler2D uWorldMap, uDetailMap, uWater, uOther, uRegion;
uniform vec4 uDetail;     // place of the south-west corner of the detailed map, and its size
uniform float uMaxFound, uShowFound, uShowRain, uShowAll, uGraticule;
uniform vec4 uBrush;      // place, radius [radians], visible
uniform vec3 uRegionColour;
uniform bool uOnlyOutline;
uniform float uMaxAir;
uniform vec2 uShadow;     // how much the upper and lower layer count for their shadow
out vec4 colour;

float inRegion(ivec2 c) {
  if (any(lessThan(c, ivec2(0))) || any(greaterThanEqual(c, ivec2(uGridSize)))) return 0.;
  return texelFetch(uRegion, c, 0).x > 0. ? 1. : 0.;
}
// Outline of the region, along the edges of its cells
float outline(vec2 cell, vec2 px) {
  ivec2 c = ivec2(floor(cell + .5));
  vec2 f = cell + .5 - vec2(c);
  float here = inRegion(c), line = 0.;
  line = max(line, abs(here - inRegion(c - ivec2(1, 0))) * (1. - smoothstep(1., 2., f.x / px.x)));
  line = max(line, abs(here - inRegion(c + ivec2(1, 0))) * (1. - smoothstep(1., 2., (1. - f.x) / px.x)));
  line = max(line, abs(here - inRegion(c - ivec2(0, 1))) * (1. - smoothstep(1., 2., f.y / px.y)));
  line = max(line, abs(here - inRegion(c + ivec2(0, 1))) * (1. - smoothstep(1., 2., (1. - f.y) / px.y)));
  return line;
}
float lineAt(float x, float width) { return 1. - smoothstep(0., 1., abs(x) / fwidth(x) - width); }

void main() {
  vec3 up = normalize(vUp), look = normalize(uEye - vPosition);
  vec2 cell = placeToCell(vPlace), px = fwidth(cell);
  vec2 outside = max(-.5 - cell, cell - (uGridSize - .5));
  float away = max(outside.x, outside.y);  // in cells; negative inside the domain
  bool inside = away < 0.;
  if (uOnlyOutline) {
    colour = inside && dot(up, look) > 0. ? vec4(uRegionColour, 1.) * outline(cell, px) * .8 : vec4(0.);
    return;
  }

  vec4 map = texture(uWorldMap, vec2((vPlace.x + uCentre.x) / 6.2831853 + .5, .5 - vPlace.y / 3.14159265));
  vec2 detail = (vPlace - uDetail.xy) / uDetail.zw;
  vec4 sharp = texture(uDetailMap, vec2(detail.x, 1. - detail.y));
  if (all(greaterThan(detail, vec2(0.))) && all(lessThan(detail, vec2(1.)))) map = sharp;

  float light = .78 + .3 * max(0., dot(up, normalize(uUp + .8 * uNorth - .7 * uEast)));
  vec3 base = mix(vec3(.036, .082, .138), vec3(.205, .232, .255), map.r);
  base = mix(base, vec3(.045, .085, .135), map.b * .85 * map.r);

  vec2 image = cellToImage(cell);
  vec4 water = texture(uWater, image), other = texture(uOther, image);

  // All water in the air, as a grey haze
  if (inside) base = mix(base, vec3(.62, .68, .75), uShowAll * smoothstep(12., 60., other.y) * .55);

  // Shadow of the tracked water, to see where it is
  if (inside) base *= 1. - .45 * smoothstep(.03, .3, scale(dot(water.xy, uShadow), uMaxAir));

  float covered = 0.;
  if (inside && uShowFound > 0.) {
    float t = scale(water.z, uMaxFound);
    covered = smoothstep(.02, .30, t) * uShowFound;
    base = mix(base, ramp(t, 0.), covered);
  }
  // Rain now: blue-white, dotted so that it can be told from the layers above it
  if (inside && uShowRain > 0.) {
    float t = clamp(water.w / 4., 0., 1.);
    vec2 dots = fract(gl_FragCoord.xy / 5.) - .5;
    base = mix(base, vec3(.75, .90, 1.), uShowRain * sqrt(t) * .75 * (1. - smoothstep(.12, .3, length(dots))));
  }

  // Lines
  vec2 degrees10 = (vPlace + vec2(uCentre.x, 0.)) * 57.29578 / 10.;
  vec2 grid = degrees10 - round(degrees10);
  float graticule = max(lineAt(grid.x, .1), lineAt(grid.y, .1)) * uGraticule;
  base += graticule * .035;
  base = mix(base, mix(vec3(.62, .74, .84), vec3(.96), covered), map.g * (.62));

  if (!inside) base *= mix(.8, .45, smoothstep(0., 3., away));
  base = mix(base, vec3(.55, .66, .78), lineAt(away, .4) * .7);

  if (inside) base = mix(base, uRegionColour, max(outline(cell, px), inRegion(ivec2(floor(cell + .5))) * .10));
  if (uBrush.w > 0.) {
    vec2 h = vec2(uBrush.x - vPlace.x, uBrush.y - vPlace.y);
    float angle = 2. * asin(min(1., sqrt(pow(sin(h.y / 2.), 2.) + cos(vPlace.y) * cos(uBrush.y) * pow(sin(h.x / 2.), 2.))));
    base = mix(base, uRegionColour, lineAt(angle - uBrush.z, .8) * .9);
  }

  // Air at the edge of the globe
  float rim = pow(1. - max(0., dot(up, look)), 3.) * (1. - uFlat);
  colour = vec4(base * light + vec3(.10, .22, .38) * rim, 1.);
}`;

// Behind the globe
export const SKY_FRAGMENT = HEAD + `
uniform vec3 uEye, uForward, uRight, uAbove;
uniform vec2 uLens, uResolution, uShift;
uniform float uFlat;
out vec4 colour;
void main() {
  vec2 p = gl_FragCoord.xy / uResolution * 2. - 1.;
  vec3 ray = normalize(uForward + uRight * (p.x - uShift.x) * uLens.x + uAbove * (p.y - uShift.y) * uLens.y);
  float closest = length(uEye - ray * dot(uEye, ray));
  float glow = exp(-max(0., closest - 1.) * 14.) * (1. - uFlat);
  colour = vec4(vec3(.020, .031, .051) + vec3(.05, .13, .24) * glow, 1.);
}`;

// The tracked water in a layer: a surface that is higher where there is more
const HEIGHT = `
uniform sampler2D uWater;
uniform float uMaxAir, uBase, uRelief;
uniform vec2 uLayers;      // how much of the upper and the lower layer to count
float amount(vec2 cell) { return dot(texture(uWater, cellToImage(cell)).xy, uLayers); }
float heightAt(vec2 cell) { return uBase + uRelief * sqrt(clamp(amount(cell) / uMaxAir, 0., 1.)); }
`;

export const SHEET_VERTEX = HEAD + WORLD + HEIGHT + `
uniform ivec2 uMesh;
uniform vec2 uFlip;        // draw what is far away first
out vec2 vCell; out vec3 vPosition; out vec3 vUp;
void main() {
  int square = gl_VertexID / 6, corner = gl_VertexID % 6;
  ivec2 at = ivec2(square % uMesh.x, square / uMesh.x)
    + ivec2(corner == 1 || corner == 2 || corner == 4 ? 1 : 0, corner == 2 || corner == 4 || corner == 5 ? 1 : 0);
  vec2 f = vec2(at) / vec2(uMesh);
  f = mix(f, 1. - f, uFlip);
  vCell = f * (uGridSize - 1.);
  vec2 p = cellToPlace(vCell);
  vPosition = place(p, heightAt(vCell));
  vUp = upAt(p);
  gl_Position = uMatrix * vec4(vPosition, 1.);
}`;

export const SHEET_FRAGMENT = HEAD + WORLD + HEIGHT + COLOUR + `
in vec2 vCell; in vec3 vPosition; in vec3 vUp;
uniform float uOpacity;
out vec4 colour;
void main() {
  float t = scale(amount(vCell), uMaxAir);
  float cover = smoothstep(.04, .22, t);
  if (cover < .01) discard;
  // Light from the north-west, on the slopes of the surface
  float e = 1.;
  vec2 slope = vec2(heightAt(vCell + vec2(e, 0)) - heightAt(vCell - vec2(e, 0)),
                    heightAt(vCell - vec2(0, e)) - heightAt(vCell + vec2(0, e)))
    / (2. * e * abs(uGridOrigin.zw) * vec2(cos(cellToPlace(vCell).y), 1.));
  vec3 up = normalize(vUp);
  vec3 east = normalize(cross(vec3(0., 0., 1.), up)), north = cross(up, east);
  vec3 normal = normalize(up - east * slope.x - north * slope.y);
  vec3 sun = normalize(up * .9 - east * .8 + north * .6);
  float light = .62 + .55 * max(0., dot(normal, sun));
  vec3 look = normalize(uEye - vPosition);
  float shine = pow(max(0., dot(normal, normalize(sun + look))), 40.) * .22;
  float edge = pow(1. - abs(dot(normal, look)), 2.) * .25;
  vec3 c = ramp(t, 1.) * light + shine + edge * vec3(.3, .55, .8);
  float alpha = cover * uOpacity * mix(.62, 1., t);
  colour = vec4(c * alpha, alpha);
}`;

// Particles that go along with the wind. Decoration: they don't carry any water.
const HASH = `
float hash(uint n) {
  n = (n ^ 61u) ^ (n >> 16); n *= 9u; n ^= n >> 4; n *= 0x27d4eb2du; n ^= n >> 15;
  return float(n & 0xffffffu) / 16777216.;
}
`;
export const PARTICLE_STEP = HEAD + HASH + `
uniform sampler2D uParticles;  // cell x, y, age, life
uniform sampler2D uWind, uOther;
uniform vec2 uGridSize;
uniform vec4 uPerSecond;       // cells per (m/s) per second: x at the first row, change per row; y
uniform float uSeconds;        // model time that passes; negative when going back
uniform int uRound;
uniform bool uPeriodic;
layout(location = 0) out vec4 next;
layout(location = 1) out vec4 history;
void main() {
  ivec2 at = ivec2(gl_FragCoord.xy);
  int width = textureSize(uParticles, 0).x;
  uint id = uint(at.y * width + at.x);
  vec4 p = texelFetch(uParticles, at, 0);
  vec4 wind = texture(uWind, (p.xy + .5) / uGridSize);
  vec2 v = id % 2u == 0u ? wind.xy : wind.zw;   // half of them in the upper layer
  float lat = uPerSecond.x + p.y * uPerSecond.y;
  vec2 move = vec2(v.x * uPerSecond.z / max(.05, cos(lat)), v.y * uPerSecond.w) * uSeconds;
  p.xy += clamp(move, -4., 4.);
  p.z += 1.;
  if (uPeriodic) p.x = mod(p.x + .5, uGridSize.x) - .5;
  bool outside = any(lessThan(p.xy, vec2(-.5))) || any(greaterThan(p.xy, uGridSize - .5));
  if (p.w == 0. || p.z > p.w || outside) {
    uint n = id * 7919u + uint(uRound) * 104729u;
    p = vec4(hash(n) * uGridSize.x - .5, hash(n + 1u) * uGridSize.y - .5, 0., 50. + 90. * hash(n + 2u));
    // Not all at the same time in the beginning
    if (uRound < 2) p.z = floor(hash(n + 3u) * p.w);
  }
  next = p;
  history = p;
}`;

const RIBBON = `
uniform vec2 uPixel;   // size of a pixel, for coordinates from -1 to 1
// Give a line some width on the screen
vec4 ribbon(vec4 a, vec4 b, float along, float side, float width) {
  vec2 direction = (b.xy / b.w - a.xy / a.w) / uPixel;
  float size = length(direction);
  vec2 normal = size > .001 ? vec2(-direction.y, direction.x) / size : vec2(0.);
  vec4 p = mix(a, b, along);
  p.xy += normal * side * width * uPixel * p.w;
  return p;
}
`;
export const TRAIL_VERTEX = HEAD + WORLD + HEIGHT + RIBBON + `
uniform sampler2DArray uHistory;
uniform sampler2D uOther;
uniform int uHead, uLength;
uniform float uFraction;      // between two updates
uniform vec2 uShowLayers;
uniform vec2 uBases;          // height of the upper and lower layer
uniform float uWidth;
out float vAlpha; out float vTracked;
vec4 at(ivec2 id, int back) {
  int n = (uHead - back + 2 * uLength) % uLength;
  return texelFetch(uHistory, ivec3(id, n), 0);
}
vec4 smoothAt(ivec2 id, int back, out bool broken) {
  vec4 older = at(id, back + 1), newer = at(id, back);
  broken = newer.z <= older.z || distance(newer.xy, older.xy) > 8.;
  return mix(older, newer, uFraction);
}
void main() {
  int width = textureSize(uHistory, 0).x;
  ivec2 id = ivec2(gl_InstanceID % width, gl_InstanceID / width);
  int segment = gl_VertexID / 6, corner = gl_VertexID % 6;
  float along = corner == 1 || corner == 2 || corner == 4 ? 1. : 0.;
  float side = corner == 2 || corner == 4 || corner == 5 ? 1. : -1.;
  bool broken1, broken2;
  vec4 a = smoothAt(id, segment, broken1), b = smoothAt(id, segment + 1, broken2);
  bool isUpper = gl_InstanceID % 2 == 0;
  float show = isUpper ? uShowLayers.x : uShowLayers.y;
  float base = isUpper ? uBases.x : uBases.y;
  vTracked = 0.; vAlpha = 0.;
  gl_Position = vec4(2., 2., 2., 1.);
  if (broken1 || broken2 || show == 0.) return;
  float tail = 1. - (float(segment) + along) / float(uLength - 2);
  vec2 layer = isUpper ? vec2(1., 0.) : vec2(0., 1.);
  float ha = base + uRelief * 1.03 * sqrt(clamp(dot(texture(uWater, cellToImage(a.xy)).xy, layer) / uMaxAir, 0., 1.));
  float hb = base + uRelief * 1.03 * sqrt(clamp(dot(texture(uWater, cellToImage(b.xy)).xy, layer) / uMaxAir, 0., 1.));
  vec3 pa = place(cellToPlace(a.xy), ha + .0008), pb = place(cellToPlace(b.xy), hb + .0008);
  vTracked = smoothstep(.02, .35, texture(uOther, cellToImage(a.xy)).w);
  float life = min(1., a.z / 12.) * min(1., (a.w - a.z) / 12.);
  vAlpha = show * tail * life * mix(.13, .62, vTracked);
  gl_Position = ribbon(uMatrix * vec4(pa, 1.), uMatrix * vec4(pb, 1.), along, side, uWidth * mix(.35, 1., tail));
}`;
export const TRAIL_FRAGMENT = HEAD + `
in float vAlpha; in float vTracked;
out vec4 colour;
void main() {
  vec3 c = mix(vec3(.66, .76, .86), vec3(.85, .96, 1.), vTracked);
  colour = vec4(c * vAlpha, vAlpha);
}`;

// Falling rain. Decoration, but there are more drops where it rains more.
export const RAIN_VERTEX = HEAD + WORLD + HASH + RIBBON + `
uniform sampler2D uWater, uOther;
uniform float uTime, uTop, uWidth;
uniform vec3 uRegionColour;
out float vAlpha; out vec3 vColour;
void main() {
  uint id = uint(gl_InstanceID);
  float clock = uTime * (.8 + .4 * hash(id * 3u)) + hash(id * 3u + 1u) * 100.;
  uint n = id * 1619u + uint(floor(clock)) * 31337u;
  vec2 cell = vec2(hash(n), hash(n + 1u)) * uGridSize - .5;
  float rain = texture(uWater, cellToImage(cell)).w;
  float tagged = texture(uOther, cellToImage(cell)).x;
  vAlpha = 0.; vColour = vec3(0.);
  gl_Position = vec4(2., 2., 2., 1.);
  if (rain < .05 || hash(n + 2u) > sqrt(rain / 6.)) return;
  int corner = gl_VertexID;
  float along = corner == 1 || corner == 2 || corner == 4 ? 1. : 0.;
  float side = corner == 2 || corner == 4 || corner == 5 ? 1. : -1.;
  float fallen = fract(clock);
  vec2 p = cellToPlace(cell);
  float low = uTop * max(0., 1. - fallen * 1.2), high = uTop * min(1., max(0., 1. - fallen * 1.2) + .16);
  float inside = step(.01, tagged);
  vAlpha = mix(.02, .55, along == 1. ? 0. : 1.) * (1. - smoothstep(.8, 1., fallen)) * smoothstep(0., .1, fallen);
  vColour = mix(vec3(.72, .86, 1.), uRegionColour, inside);
  gl_Position = ribbon(uMatrix * vec4(place(p, low), 1.), uMatrix * vec4(place(p, high), 1.), along, side, uWidth * (1. + .4 * inside));
}`;
export const RAIN_FRAGMENT = HEAD + `
in float vAlpha; in vec3 vColour;
out vec4 colour;
void main() { colour = vec4(vColour * vAlpha, vAlpha); }`;
