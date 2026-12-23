// Small helpers around WebGL2. No library: this is all we need.

export const VERTEX_FULL = `#version 300 es
// One triangle that covers the whole image
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(p * 2. - 1., 0., 1.);
}`;

export function createContext(canvas, antialias = true) {
  const gl = canvas.getContext("webgl2", {
    antialias, alpha: false, powerPreference: "high-performance", preserveDrawingBuffer: false,
  });
  if (!gl) throw new Error("This page needs WebGL2, and this browser doesn't offer it.");
  if (!gl.getExtension("EXT_color_buffer_float"))
    throw new Error("This page calculates on the graphics card, and needs 32-bit float images for that (EXT_color_buffer_float).");
  return gl;
}

export function rendererName(gl) {
  const info = gl.getExtension("WEBGL_debug_renderer_info");
  return gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
}

export function isSoftware(name) {
  return /swiftshader|llvmpipe|software|basic render/i.test(name);
}

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader);
    const line = Number(/0:(\d+)/.exec(log)?.[1] ?? 0);
    throw new Error(`Shader error: ${log}\n${source.split("\n").slice(Math.max(0, line - 3), line + 2).join("\n")}`);
  }
  return shader;
}

/** Program with a `set({name: value})` that picks the right kind of uniform. */
export function createProgram(gl, vertex, fragment) {
  const program = gl.createProgram();
  gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, vertex));
  gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, fragment));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS))
    throw new Error(`Program error: ${gl.getProgramInfoLog(program)}`);

  const uniforms = new Map();
  let units = 0;
  for (let i = 0; i < gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS); i++) {
    const { name, type, size } = gl.getActiveUniform(program, i);
    const place = gl.getUniformLocation(program, name);
    const sampler = type === gl.SAMPLER_2D || type === gl.SAMPLER_2D_ARRAY;
    uniforms.set(name.replace("[0]", ""), { type, size, place, unit: sampler ? units++ : null });
  }
  return {
    program,
    use() { gl.useProgram(program); return this; },
    set(values) {
      for (const [name, v] of Object.entries(values)) {
        const u = uniforms.get(name);
        if (!u) continue; // not used by this shader
        switch (u.type) {
          case gl.FLOAT: gl.uniform1f(u.place, v); break;
          case gl.INT: case gl.BOOL: gl.uniform1i(u.place, v); break;
          case gl.INT_VEC2: gl.uniform2i(u.place, ...v); break;
          case gl.FLOAT_VEC2: gl.uniform2f(u.place, ...v); break;
          case gl.FLOAT_VEC3: gl.uniform3f(u.place, ...v); break;
          case gl.FLOAT_VEC4: gl.uniform4f(u.place, ...v); break;
          case gl.FLOAT_MAT4: gl.uniformMatrix4fv(u.place, false, v); break;
          case gl.SAMPLER_2D: case gl.SAMPLER_2D_ARRAY:
            gl.activeTexture(gl.TEXTURE0 + u.unit);
            gl.bindTexture(u.type === gl.SAMPLER_2D ? gl.TEXTURE_2D : gl.TEXTURE_2D_ARRAY, v);
            gl.uniform1i(u.place, u.unit);
            break;
          default: throw new Error(`No setter for uniform ${name}`);
        }
      }
      return this;
    },
  };
}

export function createTexture(gl, format, width, height, { filter = gl.NEAREST, wrap = gl.CLAMP_TO_EDGE, layers = 0 } = {}) {
  const target = layers ? gl.TEXTURE_2D_ARRAY : gl.TEXTURE_2D;
  const texture = gl.createTexture();
  gl.bindTexture(target, texture);
  if (layers) gl.texStorage3D(target, 1, format, width, height, layers);
  else gl.texStorage2D(target, 1, format, width, height);
  gl.texParameteri(target, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(target, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(target, gl.TEXTURE_WRAP_S, wrap);
  gl.texParameteri(target, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return texture;
}

/** Framebuffer to write several textures at once. */
export function createTarget(gl, textures) {
  const target = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, target);
  textures.forEach((t, i) =>
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0));
  gl.drawBuffers(textures.map((_, i) => gl.COLOR_ATTACHMENT0 + i));
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE)
    throw new Error("The graphics card can't write this kind of image.");
  return target;
}
