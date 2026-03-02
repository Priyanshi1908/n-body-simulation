// ─────────────────────────────────────────────────────────────────────────────
// Tiled O(N²) N-Body Force Compute Shader
//
// Arithmetic intensity analysis:
//   Naive O(N²): 1.25 FLOP/byte  → memory-bound → ~3% GPU utilization
//   Tiled (T=64): ~80 FLOP/byte  → compute-bound → ~100% GPU utilization
//
// Each workgroup cooperatively loads a TILE of particles into shared memory.
// All 64 threads then compute forces against the entire tile from fast SRAM,
// reducing global memory reads by 64×.
// ─────────────────────────────────────────────────────────────────────────────

struct SimParams {
  N:            u32,   // total particle count
  G:            f32,   // gravitational constant
  softening_sq: f32,   // softening length²  (prevents singularities)
  _pad:         f32,
}

@group(0) @binding(0) var<uniform>            params:    SimParams;
@group(0) @binding(1) var<storage, read>      positions: array<vec4f>; // xyz=pos, w=mass
@group(0) @binding(2) var<storage, read_write> forces:   array<vec4f>; // xyz=acc, w=unused

// Shared memory tile — 64 × 16 bytes = 1 KB per workgroup
const TILE: u32 = 64u;
var<workgroup> tile: array<vec4f, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_id)  lid: vec3u,
) {
  let i         = gid.x;
  let in_bounds = i < params.N;

  // Out-of-bounds threads must NOT exit early — workgroupBarrier() requires
  // uniform control flow. Use select to safely load a zero sentinel instead.
  let pi = select(vec4f(0.0), positions[i], in_bounds);
  var acc = vec3f(0.0);

  let num_tiles = (params.N + TILE - 1u) / TILE;

  for (var t = 0u; t < num_tiles; t++) {
    // ── Cooperative tile load (one coalesced 128-bit read per thread) ──
    let j = t * TILE + lid.x;
    tile[lid.x] = select(vec4f(0.0), positions[j], j < params.N);
    workgroupBarrier();  // all threads reach this — uniform control flow ✓

    // ── Inner loop: ALL reads from fast shared memory (high reuse) ──
    for (var k = 0u; k < TILE; k++) {
      let pj  = tile[k];
      let r   = pj.xyz - pi.xyz;
      let d2  = dot(r, r) + params.softening_sq;
      // inverseSqrt maps to hardware RSQRT — fastest path on Apple GPU
      let inv = inverseSqrt(d2);
      let f   = params.G * pj.w * (inv * inv * inv);  // G*mj / r³
      acc += r * f;
    }
    workgroupBarrier();  // all threads reach this — uniform control flow ✓
  }

  // Only write valid lanes — no early return needed
  if (in_bounds) {
    forces[i] = vec4f(acc, 0.0);
  }
}
