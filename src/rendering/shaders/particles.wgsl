// ─────────────────────────────────────────────────────────────────────────────
// Particle Billboard Renderer — Gaussian splats, blackbody colours, HDR
// ─────────────────────────────────────────────────────────────────────────────

// WGSL alignment rules: vec3f requires 16-byte alignment, vec2f requires 8.
// All offsets here are manually verified.
struct RenderParams {
  proj:           mat4x4<f32>,  // offset   0, size 64
  view:           mat4x4<f32>,  // offset  64, size 64
  screen_size:    vec2f,        // offset 128, size  8
  particle_scale: f32,          // offset 136, size  4
  max_speed:      f32,          // offset 140, size  4
  time:           f32,          // offset 144, size  4
  _pad0:          f32,          // offset 148, size  4
  _pad1:          f32,          // offset 152, size  4
  _pad2:          f32,          // offset 156, size  4
  // Total: 160 bytes
}

@group(0) @binding(0) var<uniform>       rp:         RenderParams;
@group(0) @binding(1) var<storage, read> positions:  array<vec4f>; // xyz=pos, w=mass
@group(0) @binding(2) var<storage, read> velocities: array<vec4f>; // xyz=vel

struct VertexOut {
  @builtin(position) pos: vec4f,
  @location(0) uv:   vec2f,
  @location(1) color: vec4f,  // HDR RGB + alpha
}

// Blackbody approximation: t ∈ [0,1] → stellar colour
fn blackbody(t: f32) -> vec3f {
  let cold = vec3f(1.0, 0.35, 0.08);  // M-type red
  let mid  = vec3f(1.0, 0.92, 0.70);  // G-type yellow-white
  let hot  = vec3f(0.65, 0.78, 1.0);  // O-type blue-white
  if (t < 0.5) {
    return mix(cold, mid, t * 2.0);
  }
  return mix(mid, hot, (t - 0.5) * 2.0);
}

@vertex
fn vs_main(
  @builtin(vertex_index)   vtx:  u32,
  @builtin(instance_index) inst: u32,
) -> VertexOut {
  // Quad corners — 6 verts (2 triangles), CCW
  let corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f( 1.0, -1.0), vec2f(-1.0,  1.0),
    vec2f(-1.0,  1.0), vec2f( 1.0, -1.0), vec2f( 1.0,  1.0),
  );
  let uv   = corners[vtx];
  let pos  = positions[inst];
  let vel  = velocities[inst];

  // View-space billboard: transform center, then offset in view-XY (screen-aligned)
  let view_center = rp.view * vec4f(pos.xyz, 1.0);
  let clip_center = rp.proj * view_center;

  // Pixel radius: proportional to mass^(1/3), clamped to reasonable screen size
  let radius_px = clamp(pow(max(pos.w, 0.001), 0.33) * rp.particle_scale, 1.0, 32.0);

  // NDC offset (perspective-correct screen-space billboard)
  let ndc_off = uv * radius_px * (2.0 / rp.screen_size) * clip_center.w;

  // Colour from kinetic energy (speed → temperature)
  let speed = length(vel.xyz);
  let t     = clamp(speed / max(rp.max_speed, 0.001), 0.0, 1.0);
  let rgb   = blackbody(t);
  // HDR brightness from mass (log scale so black holes really glow)
  let br    = 1.0 + log(max(pos.w, 1.0)) * 1.5;

  var out: VertexOut;
  out.pos   = clip_center + vec4f(ndc_off, 0.0, 0.0);
  out.uv    = uv;
  out.color = vec4f(rgb * br, 1.0);
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4f {
  let r2    = dot(in.uv, in.uv);
  if (r2 > 1.0) { discard; }
  let alpha = exp(-r2 * 3.5);  // Gaussian falloff
  return vec4f(in.color.rgb * alpha, alpha);
}
