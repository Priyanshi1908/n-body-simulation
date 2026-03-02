// ─────────────────────────────────────────────────────────────────────────────
// Trail Fade Pass — multiply trail texture by decay factor each frame.
// Renders a fullscreen quad that multiplies all pixels by `decay`.
// After this pass, new particles are drawn additively on top.
// ─────────────────────────────────────────────────────────────────────────────

struct FadeParams {
  decay: f32,    // 0.95 – 0.99 typical
  _pad0: f32,
  _pad1: f32,
  _pad2: f32,
}

@group(0) @binding(0) var<uniform> fp:      FadeParams;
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
fn fs_main(in: VSOut) -> @location(0) vec4f {
  let col = textureSample(src_tex, smp, in.uv);
  return col * fp.decay;
}
