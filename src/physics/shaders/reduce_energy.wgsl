// ─────────────────────────────────────────────────────────────────────────────
// Energy Reduction Shader — Parallel sum of kinetic energy
//
// Pass 1: Each workgroup sums its chunk → writes to partial_ke[]
// Pass 2 (CPU): read partial_ke, sum remainder (or dispatch a second pass)
//
// KE = Σ 0.5 * mass[i] * |vel[i]|²
// ─────────────────────────────────────────────────────────────────────────────

struct ReduceParams {
  N:         u32,
  inv_total: f32,  // 1 / total_mass (for normalizing)
  _pad0:     f32,
  _pad1:     f32,
}

@group(0) @binding(0) var<uniform>            params:     ReduceParams;
@group(0) @binding(1) var<storage, read>      positions:  array<vec4f>; // w = mass
@group(0) @binding(2) var<storage, read>      velocities: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> partial:   array<f32>;   // one per workgroup

const WG: u32 = 256u;
var<workgroup> local_sum: array<f32, 256>;

@compute @workgroup_size(256)
fn compute_ke(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id)  lid: vec3u,
  @builtin(workgroup_id)         wid: vec3u,
) {
  let i = gid.x;
  let val = select(
    0.0,
    0.5 * positions[i].w * dot(velocities[i].xyz, velocities[i].xyz),
    i < params.N
  );
  local_sum[lid.x] = val;
  workgroupBarrier();

  // Standard parallel reduction
  for (var stride = WG >> 1u; stride > 0u; stride >>= 1u) {
    if (lid.x < stride) {
      local_sum[lid.x] += local_sum[lid.x + stride];
    }
    workgroupBarrier();
  }

  if (lid.x == 0u) {
    partial[wid.x] = local_sum[0];
  }
}

// ── Second pass: sum the partial results (dispatched with 1 workgroup) ──
@group(0) @binding(3) var<storage, read_write> partials_rw: array<f32>;

@compute @workgroup_size(256)
fn sum_partials(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id)  lid: vec3u,
) {
  let n = params.N; // reused as count of partials here
  let val = select(0.0, partials_rw[gid.x], gid.x < n);
  local_sum[lid.x] = val;
  workgroupBarrier();

  for (var stride = WG >> 1u; stride > 0u; stride >>= 1u) {
    if (lid.x < stride) {
      local_sum[lid.x] += local_sum[lid.x + stride];
    }
    workgroupBarrier();
  }

  if (lid.x == 0u) {
    partials_rw[0] = local_sum[0];
  }
}
