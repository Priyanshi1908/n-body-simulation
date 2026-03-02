// ─────────────────────────────────────────────────────────────────────────────
// Procedural Deep-Field Background
// Generates a starfield with nebula-like wisps using hash + noise.
// ─────────────────────────────────────────────────────────────────────────────

struct BgParams {
  inv_proj_view: mat4x4<f32>,   // offset   0, size 64
  time:          f32,            // offset  64, size  4
  _pad0:         f32,            // offset  68, size  4
  _pad1:         f32,            // offset  72, size  4
  _pad2:         f32,            // offset  76, size  4
  // Total: 80 bytes
}

@group(0) @binding(0) var<uniform> bg: BgParams;

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0)       uv:  vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vtx: u32) -> VSOut {
  let x = f32((vtx << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vtx & 2u) * 2.0 - 1.0;
  var out: VSOut;
  out.pos = vec4f(x, y, 0.0, 1.0);
  out.uv  = vec2f((x + 1.0) * 0.5, (1.0 - y) * 0.5);
  return out;
}

// ── Hash functions ──
fn hash21(p: vec2f) -> f32 {
  var q = fract(p * vec2f(127.1, 311.7));
  q += dot(q, q + 19.19);
  return fract(q.x * q.y);
}

fn hash31(p: vec3f) -> f32 {
  var q = fract(p * vec3f(127.1, 311.7, 74.7));
  q += dot(q, q + 19.19);
  return fract(q.x * (q.y + q.z));
}

// ── Value noise ──
fn noise2(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);  // smoothstep
  return mix(
    mix(hash21(i + vec2f(0.0, 0.0)), hash21(i + vec2f(1.0, 0.0)), u.x),
    mix(hash21(i + vec2f(0.0, 1.0)), hash21(i + vec2f(1.0, 1.0)), u.x),
    u.y
  );
}

// ── Star field ──
fn starfield(uv: vec2f, scale: f32, threshold: f32) -> vec3f {
  let grid = floor(uv * scale);
  let h    = hash21(grid);
  if (h > threshold) { return vec3f(0.0); }

  let local_uv = fract(uv * scale) - 0.5;
  let d        = length(local_uv);
  let bright   = exp(-d * 60.0) * (1.0 - h / threshold);

  // Colour: mostly white-blue, some warm
  let warm = hash21(grid + 0.5) > 0.7;
  let col  = select(vec3f(0.85, 0.90, 1.0), vec3f(1.0, 0.88, 0.70), warm);
  return col * bright;
}

// ── Nebula wisps ──
fn nebula(uv: vec2f) -> vec3f {
  let n1 = noise2(uv * 3.0 + vec2f(0.0, bg.time * 0.002));
  let n2 = noise2(uv * 6.0 + vec2f(10.0, bg.time * 0.003));
  let n3 = noise2(uv * 12.0);
  let n  = n1 * 0.5 + n2 * 0.3 + n3 * 0.2;

  // Subtle colour variation: deep blue-purple nebula
  let c1 = vec3f(0.04, 0.06, 0.18);
  let c2 = vec3f(0.10, 0.03, 0.15);
  return mix(c1, c2, n) * n * 0.6;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4f {
  let uv = in.uv;

  // Layer multiple star densities
  var col = vec3f(0.0);
  col += starfield(uv, 80.0,  0.004);   // dim background stars
  col += starfield(uv, 40.0,  0.003);   // mid stars
  col += starfield(uv, 15.0,  0.002);   // bright foreground stars

  // Nebula wisps
  col += nebula(uv);

  // Vignette
  let vgn = 1.0 - smoothstep(0.4, 1.0, length(uv - 0.5) * 1.4);
  col *= vgn;

  return vec4f(col, 1.0);
}
