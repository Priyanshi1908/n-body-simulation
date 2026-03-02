// ─────────────────────────────────────────────────────────────────────────────
// Bloom Upsample — 9-tap tent filter (bi-linear upscale + additive blend)
// ─────────────────────────────────────────────────────────────────────────────

struct UpsampleParams {
  texel_size:    vec2f,
  filter_radius: f32,   // controls blur spread (0.5 – 2.0)
  _pad:          f32,
}

@group(0) @binding(0) var<uniform> up:      UpsampleParams;
@group(0) @binding(1) var          smp:     sampler;
@group(0) @binding(2) var          src_tex: texture_2d<f32>;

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

@fragment
fn fs_upsample(in: VSOut) -> @location(0) vec4f {
  let t  = up.texel_size * up.filter_radius;
  let uv = in.uv;

  // 3×3 tent filter — 9 taps
  let a = textureSample(src_tex, smp, uv + vec2f(-1.0,  1.0) * t);
  let b = textureSample(src_tex, smp, uv + vec2f( 0.0,  1.0) * t) * 2.0;
  let c = textureSample(src_tex, smp, uv + vec2f( 1.0,  1.0) * t);
  let d = textureSample(src_tex, smp, uv + vec2f(-1.0,  0.0) * t) * 2.0;
  let e = textureSample(src_tex, smp, uv + vec2f( 0.0,  0.0) * t) * 4.0;
  let f = textureSample(src_tex, smp, uv + vec2f( 1.0,  0.0) * t) * 2.0;
  let g = textureSample(src_tex, smp, uv + vec2f(-1.0, -1.0) * t);
  let h = textureSample(src_tex, smp, uv + vec2f( 0.0, -1.0) * t) * 2.0;
  let k = textureSample(src_tex, smp, uv + vec2f( 1.0, -1.0) * t);
  // Sum = 1+2+1+2+4+2+1+2+1 = 16
  return (a + b + c + d + e + f + g + h + k) / 16.0;
}
