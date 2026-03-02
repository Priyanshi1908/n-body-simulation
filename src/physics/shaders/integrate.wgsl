// ─────────────────────────────────────────────────────────────────────────────
// Integration Shader — Drift and Kick for Yoshida / Leapfrog
//
// Both operations share the same formula:  dst[i].xyz += src[i].xyz * scale
//
//   DRIFT:  src = velocities,  dst = positions   (scale = c_i * dt)
//   KICK:   src = forces,      dst = velocities  (scale = d_i * dt)
//
// Different bind groups select which buffers play src / dst.
// The .w component (mass / padding) is always preserved unchanged.
// ─────────────────────────────────────────────────────────────────────────────

struct IntegParams {
  N:     u32,
  scale: f32,  // coeff * dt  (may be negative for Yoshida middle steps)
  _pad0: f32,
  _pad1: f32,
}

@group(0) @binding(0) var<uniform>             params: IntegParams;
@group(0) @binding(1) var<storage, read>       src:    array<vec4f>;
@group(0) @binding(2) var<storage, read_write> dst:    array<vec4f>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.N) { return; }
  let d = dst[i];
  let s = src[i];
  dst[i] = vec4f(d.xyz + s.xyz * params.scale, d.w);
}
