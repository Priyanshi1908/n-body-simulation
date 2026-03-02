// ─────────────────────────────────────────────────────────────────────────────
// Bloom Downsample — 13-tap filter (Jimenez 2014 / UE4 method)
//
// First pass: extract bright regions above threshold.
// Subsequent passes: downsample with anti-flicker 13-tap filter.
// ─────────────────────────────────────────────────────────────────────────────

struct BloomParams {
  texel_size: vec2f,  // 1 / source_texture_size
  threshold:  f32,    // luminance threshold (first pass only)
  knee:       f32,    // soft knee width
}

@group(0) @binding(0) var<uniform> bp:      BloomParams;
@group(0) @binding(1) var          smp:     sampler;
@group(0) @binding(2) var          src_tex: texture_2d<f32>;

// Fullscreen triangle output
struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0)       uv:  vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vtx: u32) -> VSOut {
  // Large triangle covering NDC
  let x = f32((vtx << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vtx & 2u) * 2.0 - 1.0;
  var out: VSOut;
  out.pos = vec4f(x, y, 0.0, 1.0);
  out.uv  = vec2f((x + 1.0) * 0.5, (1.0 - y) * 0.5);
  return out;
}

fn luminance(c: vec3f) -> f32 {
  return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

// Soft-knee threshold for smooth bloom onset
fn threshold_curve(c: vec4f) -> vec4f {
  let lum  = luminance(c.rgb);
  let knee = bp.knee;
  let thr  = bp.threshold;
  var ramp = 0.0;
  if (lum > thr + knee) {
    ramp = 1.0;
  } else if (lum > thr - knee) {
    ramp = clamp((lum - (thr - knee)) / (2.0 * knee), 0.0, 1.0);
  }
  return c * ramp;
}

@fragment
fn fs_threshold(in: VSOut) -> @location(0) vec4f {
  // Simple box sample for threshold pass
  let t   = bp.texel_size;
  let uv  = in.uv;
  let col = textureSample(src_tex, smp, uv);
  return threshold_curve(col);
}

@fragment
fn fs_downsample(in: VSOut) -> @location(0) vec4f {
  let t  = bp.texel_size;
  let uv = in.uv;

  // 13-tap Karis average to reduce fireflies
  let a = textureSample(src_tex, smp, uv + vec2f(-2.0, -2.0) * t);
  let b = textureSample(src_tex, smp, uv + vec2f( 0.0, -2.0) * t);
  let c = textureSample(src_tex, smp, uv + vec2f( 2.0, -2.0) * t);
  let d = textureSample(src_tex, smp, uv + vec2f(-1.0, -1.0) * t);
  let e = textureSample(src_tex, smp, uv + vec2f( 1.0, -1.0) * t);
  let f = textureSample(src_tex, smp, uv + vec2f(-2.0,  0.0) * t);
  let g = textureSample(src_tex, smp, uv + vec2f( 0.0,  0.0) * t);
  let h = textureSample(src_tex, smp, uv + vec2f( 2.0,  0.0) * t);
  let i = textureSample(src_tex, smp, uv + vec2f(-1.0,  1.0) * t);
  let j = textureSample(src_tex, smp, uv + vec2f( 1.0,  1.0) * t);
  let k = textureSample(src_tex, smp, uv + vec2f(-2.0,  2.0) * t);
  let l = textureSample(src_tex, smp, uv + vec2f( 0.0,  2.0) * t);
  let m = textureSample(src_tex, smp, uv + vec2f( 2.0,  2.0) * t);

  // Weighted sum: inner 2×2=0.5, outer edges=0.25, outer corners=0.125, center=0.125
  return (d + e + i + j) * 0.125
       + (b + f + h + l) * 0.0625
       + (a + c + k + m) * 0.03125
       + g               * 0.125;
}
