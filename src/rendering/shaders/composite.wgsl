// ─────────────────────────────────────────────────────────────────────────────
// Composite Pass — combine trail + bloom → ACES tonemap → sRGB output
// ─────────────────────────────────────────────────────────────────────────────

struct CompositeParams {
  bloom_strength: f32,
  exposure:       f32,
  _pad:           vec2f,
}

@group(0) @binding(0) var<uniform> cp:         CompositeParams;
@group(0) @binding(1) var          smp:        sampler;
@group(0) @binding(2) var          trail_tex:  texture_2d<f32>;  // HDR accumulated trails
@group(0) @binding(3) var          bloom_tex:  texture_2d<f32>;  // bloom mip level 0
@group(0) @binding(4) var          bg_tex:     texture_2d<f32>;  // procedural starfield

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

// ACES filmic tonemapping (Hill 2017 approximation)
fn aces_filmic(x: vec3f) -> vec3f {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

// Linear to sRGB gamma
fn linear_to_srgb(c: vec3f) -> vec3f {
  return select(
    1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055,
    c * 12.92,
    c < vec3f(0.0031308)
  );
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4f {
  let trail = textureSample(trail_tex, smp, in.uv);
  let bloom = textureSample(bloom_tex, smp, in.uv);
  let bg    = textureSample(bg_tex,    smp, in.uv);

  // Compose: background behind particles, bloom on top
  var hdr = bg.rgb * max(0.0, 1.0 - trail.a);
  hdr += trail.rgb;
  hdr += bloom.rgb * cp.bloom_strength;

  // Exposure adjustment
  hdr *= cp.exposure;

  // Tonemap + gamma
  let ldr = linear_to_srgb(aces_filmic(hdr));
  return vec4f(ldr, 1.0);
}
