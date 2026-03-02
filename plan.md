# N-Body Simulation — Competition Master Plan

> **Goal**: Build the best N-body simulation application ever created for the web.
> 10,000 particles. Zero lag. Runs on mobile. Educationally rich. Visually breathtaking.

---

## The Core Physics Insight (Why This Plan Wins)

### Arithmetic Intensity Analysis

**Naive O(N²)** — every particle reads every other from global GPU memory:
- N=10K → 100M pair evaluations / frame
- Global memory reads per thread: 10,000 × 16 bytes = **160 KB**
- FLOPs per thread: 10,000 × 20 = **200K FLOPs**
- Arithmetic intensity: 200K / 160K = **1.25 FLOP/byte** → memory-bound → ~3.5% of peak GPU used

**Tiled O(N²) with TILE_SIZE=64** — workgroup loads tiles into shared memory cooperatively:
- Each thread reads 1 particle per tile to shared mem: 157 tiles × 16 bytes = **2,512 bytes** from GMEM
- Each thread reuses all 64 particles in shared tile: 157 × 64 × 20 = **200,960 FLOPs**
- Arithmetic intensity: 200,960 / 2,512 = **~80 FLOP/byte** → compute-bound → ~100% GPU utilization

Apple M2 GPU ridge point: ~36 FLOP/byte. At 80 FLOP/byte, we are **above the ridge** — fully compute-bound.

**Tiling gives us 64× improvement in arithmetic intensity.** This is the foundational technical win.

### 60fps Feasibility
- Tiled O(N²), N=10K: ~1-3ms per force evaluation on M2
- Yoshida 4th order (4 force evals): ~8-12ms physics
- Bloom + render: ~3-4ms
- Total: ~12-16ms → **60fps is achievable on Apple Silicon and high-end mobile**

---

## Technology Stack (Final Decisions)

| Layer | Technology | Reason |
|-------|-----------|--------|
| Physics compute | **WebGPU Compute Shaders (WGSL)** | True GPU parallelism, shared memory tiles |
| Rendering | **WebGPU Render Pipeline** | Same device, zero data copies |
| Integration | **Yoshida 4th Order Symplectic** | 4 force evals, near-perfect energy conservation |
| Bloom | **Mip-chain downsample + Kawase upsample** | AAA game quality, used in UE5/Unity HDRP |
| Fallback | **WebGL2** | For unsupported browsers |
| Build | **Vite 5 + TypeScript 5** | Zero-config, native ESM, fast HMR |
| Types | **@webgpu/types** | Full WebGPU type coverage |
| UI | **Vanilla CSS + TypeScript** | No framework overhead |
| Audio | **Web Audio API** | Orbital sonification |
| Gyroscope | **DeviceOrientation API** | Tilt-to-gravity on mobile |

**No Three.js. No React. No framework tax. Pure performance.**

---

## Physics Architecture

### Algorithm: Tiled O(N²) Force Compute

```wgsl
// pipeline constants — tunable without recompile
override TILE_SIZE: u32 = 64u;
override SOFTENING_SQ: f32 = 0.01f;

var<workgroup> tile: array<vec4f, TILE_SIZE>; // 1KB shared mem per workgroup

@compute @workgroup_size(TILE_SIZE)
fn force_kernel(@builtin(global_invocation_id) gid: vec3u,
                @builtin(local_invocation_id) lid: vec3u) {
    let i = gid.x;
    if (i >= params.N) { return; }

    let pi = positions[i]; // vec4f: xyz=pos, w=mass
    var acc = vec3f(0.0);
    let num_tiles = (params.N + TILE_SIZE - 1u) / TILE_SIZE;

    for (var t = 0u; t < num_tiles; t++) {
        // Cooperative tile load — one coalesced read per thread
        let j = t * TILE_SIZE + lid.x;
        tile[lid.x] = select(vec4f(0.0), positions[j], j < params.N);
        workgroupBarrier();

        // High-reuse inner loop — all reads from fast shared memory
        for (var k = 0u; k < TILE_SIZE; k++) {
            let pj = tile[k];
            let r = pj.xyz - pi.xyz;
            let dist_sq = dot(r, r) + SOFTENING_SQ;
            let inv_dist3 = inverseSqrt(dist_sq) * (1.0 / dist_sq);
            acc += r * (params.G * pj.w * inv_dist3);
        }
        workgroupBarrier();
    }
    forces[i] = vec4f(acc, 0.0);
}
```

### Integrator: Yoshida 4th Order Symplectic

Yoshida coefficients (near-perfect long-term energy conservation):
```
w₁ =  1.3512071919596577
w₀ = -1.7024143839193153
c = [w₁/2, (w₀+w₁)/2, (w₀+w₁)/2, w₁/2]
d = [w₁,    w₀,        w₁          ]
```

4 force evaluations per frame. Each: one GPU compute dispatch. Fallback to leapfrog (1 eval) when frame time > 14ms.

### Memory Layout (float4-aligned, 128-bit transactions)

```
Buffer 0 — positions + mass:  [x, y, z, mass] × N  →  160 KB
Buffer 1 — velocities:        [vx, vy, vz, 0]  × N  →  160 KB
Buffer 2 — forces:            [fx, fy, fz, 0]  × N  →  160 KB
Buffer 3 — yoshida k1:        [x, y, z, 0]     × N  →  160 KB  (intermediate)
Buffer 4 — yoshida k2:        [x, y, z, 0]     × N  →  160 KB  (intermediate)
Total GPU memory:                                      ~800 KB
```

Each particle = one 128-bit memory transaction. No alignment waste.

---

## Rendering Architecture

### Particle Rendering: Analytical Gaussian Billboard Quads

No texture atlas. Compute the Gaussian analytically in the fragment shader — zero texture bandwidth, perfect quality at any size.

```wgsl
@fragment
fn fs_particle(@location(0) uv: vec2f,
               @location(1) color: vec4f,
               @location(2) mass_vel: f32) -> @location(0) vec4f {
    let r2 = dot(uv, uv);
    if (r2 > 1.0) { discard; }
    let alpha = exp(-r2 * 4.0);  // Gaussian falloff
    let brightness = color.rgb * alpha * mass_vel;
    return vec4f(brightness, alpha);  // HDR: values >> 1.0 are fine
}
```

### HDR + Bloom Pipeline

```
Particle Render → HDR Buffer (rgba16float)
                         ↓
             Bloom Threshold Extract
                         ↓
             Mip Downsample × 5 levels (13-tap filter)
                         ↓
             Kawase Upsample × 5 levels (tent filter, additive)
                         ↓
             Composite: HDR + bloom_rt
                         ↓
             ACES Filmic Tonemapping → LDR
                         ↓
             Trail Fade: blend(current, trail_rt, 0.05) → trail_rt
                         ↓
             Present (sRGB)
```

Bloom render targets: `rgba16float` → half the bandwidth of `rgba32float`. Float16 is perceptually lossless for bloom.

### Star Color: Blackbody Radiation Mapping

Particles get color from their "temperature" (proxy: kinetic energy + mass):

```
O-type  (hottest):  Blue-white  #9BB0FF  — high mass, high velocity
B-type:             Blue-white  #AABFFF
A-type:             White       #CAD7FF
F-type:             Yellow-white #F8F7FF
G-type (Sun-like):  Yellow      #FFF4EA
K-type:             Orange      #FFD2A1
M-type  (coolest):  Red         #FFCC6F  — low mass, low velocity
```

HDR brightness scales with mass³/². Particle size scales with mass¹/³.

### 3D Rendering: Full 3D Physics + Perspective Camera

Forces computed in 3D (xyz). Camera system:
- Arcball rotation (mouse drag / two-finger rotate on mobile)
- Auto-orbit mode: camera slowly revolves around center of mass
- Auto-cinematic: zooms in on detected events (mergers, ejections)
- Logarithmic depth buffer (prevents z-fighting across large scale range)
- Field of view: 60°, near: 0.1, far: 100,000

---

## WebGPU Features Used

| Feature | Use | Performance Impact |
|---------|-----|--------------------|
| `timestamp-query` | GPU timing for Roofline display | ~0.1% overhead |
| `shader-f16` | Float16 bloom intermediates | ~20% faster bloom |
| Pipeline constants (`override`) | TILE_SIZE tuning per device | Zero runtime cost |
| `render-bundle` | Record + replay particle draw calls | -3ms CPU encoding |
| `indirect-draw` | GPU-culled particle rendering | -20-50% in zoomed views |

Feature detection before use:
```typescript
const features: GPUFeatureName[] = [];
if (adapter.features.has('timestamp-query')) features.push('timestamp-query');
if (adapter.features.has('shader-f16'))      features.push('shader-f16');
const device = await adapter.requestDevice({ requiredFeatures: features });
```

---

## Unique Features (Never Done Before in Web N-Body)

### 1. Live Roofline Model Visualization

A real-time Roofline model chart overlaid on the simulation:
- GPU timestamp queries measure actual kernel execution time
- Derive measured FLOP/s and GB/s for each compute pass
- Plot operating point on the Roofline chart (hardware peak lines computed from adapter limits)
- **Switch algorithms → watch the dot move on the chart**
  - Tiled O(N²): dot sits above ridge (compute-bound) ✓
  - Naive O(N²): dot far left of ridge (memory-bound)
  - Barnes-Hut: dot shifts left (less compute, more memory divergence)

This is the centerpiece educational feature. It makes GPU performance visible.

### 2. Gravitational Wave Visualization

Quadrupole approximation for inspiraling / merging bodies:
```
h+ ∝ (Ixx'' - Iyy'') / r    (strain in + polarization)
h× ∝ 2 × Ixy'' / r           (strain in × polarization)
```
Render as animated rings expanding from merger center. Color encodes strain amplitude. Rings slow as they expand (constant speed). Fades at r > some radius. Never done in any web N-body.

### 3. Phase Space Visualizer

Real-time split view: main simulation on left, (E, L) phase space plot on right.
- Each dot in phase space = one particle
- Bound orbits = closed curves in phase space
- Ejections = dots flying off the open boundary
- Galaxy disk formation = dots migrating to lower E states
- Toggle with keyboard shortcut

### 4. Auto-Cinematic System

Event detection + automatic camera direction:
- **Close encounter**: two particles within 3× softening → zoom in
- **Ejection**: particle exceeds escape velocity → follow it out
- **Binary capture**: two particles become gravitationally bound → frame them
- **Mass merger**: particles collide → shockwave animation + zoom
- Text annotation overlaid: "Tidal disruption event detected" etc.

### 5. Conservation Law Monitor

Real-time plots of conserved quantities:
- Total energy E = KE + |PE| (computed on GPU via reduction)
- Angular momentum L magnitude
- Linear momentum P (should be ~0 in COM frame)
- Virial ratio 2KE/|PE| (→ 1 for virialized system)

Flash warning if energy drift > 0.1% — demonstrates integrator quality.

### 6. Gyroscope Gravity (Mobile)

DeviceOrientationEvent maps phone tilt to the gravitational direction:
- Tilt phone → all particles feel gravity in that direction
- Creates natural finger-physics interaction
- No other web N-body sim does this

### 7. Orbital Sonification

Web Audio API synthesizer driven by simulation state:
- Cluster orbital frequency → base drone pitch
- Kinetic energy → amplitude modulation
- Particle mergers → synthesized impact transient
- Background: procedural ambient pad from orbital harmonics
- Result: the simulation has music

### 8. Scientifically Correct Initial Conditions

- **Plummer sphere**: ρ(r) = (3M/4πa³)(1 + r²/a²)^(-5/2)
- **King model**: tidally truncated globular cluster with W₀ parameter
- **Miyamoto-Nagai disk**: disk + bulge galaxy model
- **NFW halo**: dark matter distribution
- **Galaxy merger**: two Miyamoto-Nagai disks on collision course at angle
- **Big bang**: isotropic expansion from point

### 9. GPU Performance Replay

Record 300 frames of per-pass GPU timestamps. Export as JSON. UI shows:
- Stacked timeline bar: [Force][Integrate][Bloom-Down][Bloom-Up][Composite]
- Lets users compare their GPU vs others (shareable link with perf data)

---

## Mobile Strategy

### Adaptive Quality Tiers

```
Tier   |  N      | Integrator  | Bloom        | Target
-------|---------|-------------|--------------|----------
High   | 10,000  | Yoshida4    | Full (5-tap) | Apple M-series, desktop GPU
Medium |  6,000  | Yoshida4    | 3-tap        | iPhone 14+, Galaxy S23+
Low    |  3,000  | Leapfrog    | 1-tap        | iPhone 12, mid Android
Tiny   |  1,500  | Leapfrog    | None         | Older mobile
WebGL2 |  1,000  | CPU Verlet  | None         | No WebGPU support
```

### Calibration Pass

At startup, run 10 frames at N=1000, measure GPU time, extrapolate:
```typescript
const tier = calibrateGPU(device, adapter);  // returns 'high' | 'medium' | 'low' | 'tiny'
```

### Thermal Management

Monitor rolling 10-frame average. If avg > 22ms, step down tier. Hysteresis: wait 5 seconds before stepping back up.

---

## Project Structure

```
n-body-simulation/
├── index.html
├── style.css
├── vite.config.ts
├── tsconfig.json
├── package.json
│
└── src/
    ├── main.ts                        # Entry point, app init
    ├── app.ts                         # Orchestrates all systems
    │
    ├── core/
    │   ├── device.ts                  # WebGPU adapter + device init
    │   ├── loop.ts                    # rAF game loop, adaptive timestep
    │   ├── buffers.ts                 # GPU buffer allocation + management
    │   └── capabilities.ts            # Feature detection, tier detection
    │
    ├── physics/
    │   ├── shaders/
    │   │   ├── force_tiled.wgsl       # *** CORE: Tiled O(N²) force kernel ***
    │   │   ├── integrate_yoshida4.wgsl # Yoshida 4th order (4 dispatches)
    │   │   ├── integrate_leapfrog.wgsl # Leapfrog fallback
    │   │   └── reduce_energy.wgsl     # GPU reduction for E, L, P computation
    │   ├── PhysicsEngine.ts           # Dispatch compute passes, collect timestamps
    │   ├── InitialConditions.ts       # Plummer, King, Miyamoto-Nagai, NFW generators
    │   └── EnergyMonitor.ts           # Conservation law computation
    │
    ├── rendering/
    │   ├── shaders/
    │   │   ├── particles.wgsl         # Gaussian billboard vertex + fragment
    │   │   ├── bloom_downsample.wgsl  # 13-tap mip-chain downsample
    │   │   ├── bloom_upsample.wgsl    # Tent filter Kawase upsample
    │   │   ├── composite.wgsl         # HDR composite + ACES tonemap
    │   │   ├── trail_fade.wgsl        # Multiplicative trail accumulation
    │   │   ├── background.wgsl        # Procedural deep field starfield
    │   │   └── grav_waves.wgsl        # Gravitational wave ring animation
    │   ├── Renderer.ts                # Orchestrates all render passes
    │   ├── ParticleRenderer.ts        # Billboard quads, color from state
    │   ├── BloomPipeline.ts           # Full mip-chain bloom system
    │   ├── TrailSystem.ts             # Temporal trail accumulation
    │   └── Camera.ts                  # 3D arcball + auto-cinematic camera
    │
    ├── scenes/
    │   ├── index.ts                   # Scene registry + loader
    │   ├── galaxy.ts                  # Miyamoto-Nagai rotating disk
    │   ├── collision.ts               # Two-galaxy merger
    │   ├── cluster.ts                 # Plummer sphere
    │   ├── solar_system.ts            # Star + planets + moons
    │   ├── black_hole.ts              # Dense cluster + central BH
    │   ├── big_bang.ts                # Isotropic expansion
    │   └── chaos.ts                   # Random velocities
    │
    ├── audio/
    │   ├── Sonification.ts            # Maps sim state to audio parameters
    │   └── Synthesizer.ts             # Web Audio API synth engine
    │
    ├── ui/
    │   ├── ControlPanel.ts            # Parameter sliders, scene picker
    │   ├── RooflineDisplay.ts         # *** UNIQUE: Live Roofline model chart ***
    │   ├── PhaseSpaceView.ts          # (E, L) phase space plot
    │   ├── EnergyPlot.ts              # Conservation law time series
    │   ├── HUD.ts                     # FPS, N, algorithm, frame time
    │   ├── NarrativeSystem.ts         # Auto-cinematic event detection
    │   └── MobileUI.ts                # Touch-optimized controls
    │
    ├── input/
    │   ├── MouseHandler.ts            # Drag, click, scroll interactions
    │   ├── TouchHandler.ts            # Multi-touch gestures
    │   └── GyroscopeHandler.ts        # DeviceOrientation gravity
    │
    └── utils/
        ├── AdaptiveQuality.ts         # Tier management, calibration
        ├── PerformanceMonitor.ts      # GPU timestamp processing, FLOP/s computation
        ├── URLState.ts                # Encode/decode sim state in URL hash
        └── Export.ts                  # Screenshot, video (MediaRecorder)
```

---

## Build Stages

### Stage 1 — Core Engine (Get physics right first)
- [ ] Vite + TypeScript + `@webgpu/types` project setup
- [ ] WebGPU device init with full feature detection
- [ ] Float4-aligned GPU buffer management
- [ ] `force_tiled.wgsl` — tiled O(N²) compute shader with pipeline constants
- [ ] `integrate_leapfrog.wgsl` — basic integration to verify correctness
- [ ] Energy conservation test: isolated two-body orbit should be stable for 10K+ steps
- [ ] rAF game loop with adaptive timestep
- [ ] Basic point rendering (verify particles are moving correctly)

**Milestone: 10K particles stable at 60fps. Energy drift < 0.01% per 1000 steps.**

### Stage 2 — Visual Excellence
- [ ] `integrate_yoshida4.wgsl` — 4-pass Yoshida integration
- [ ] Billboard quad generation in vertex shader (no geometry shader needed)
- [ ] Analytical Gaussian fragment shader
- [ ] Blackbody star coloring from mass + velocity
- [ ] HDR framebuffer (`rgba16float`)
- [ ] Mip-chain bloom: downsample (13-tap) + upsample (tent)
- [ ] ACES filmic tonemapping
- [ ] Trail accumulation system (temporal fade)
- [ ] Procedural deep field background
- [ ] 3D arcball camera with smooth interpolation

**Milestone: Looks stunning. Bloom, trails, color, depth.**

### Stage 3 — Physics Depth
- [ ] GPU energy reduction shader (parallel sum)
- [ ] EnergyMonitor: E, L, P, virial ratio real-time computation
- [ ] Particle merging: detect close pairs, conserve momentum, visual explosion
- [ ] Adaptive timestep: reduce dt near close encounters
- [ ] InitialConditions: Plummer, King, Miyamoto-Nagai, NFW generators
- [ ] All 8 preset scenes implemented

**Milestone: Scientifically credible initial conditions, stable mergers.**

### Stage 4 — Unique Features (The Competition Differentiators)
- [ ] `timestamp-query` pipeline integration
- [ ] PerformanceMonitor: FLOP/s and GB/s computation from timestamps
- [ ] RooflineDisplay: SVG/Canvas chart with hardware limit lines + moving dot
- [ ] Algorithm switcher: toggle naive vs tiled, show dot move on Roofline
- [ ] GravitationalWaves: quadrupole approximation rings around mergers
- [ ] PhaseSpaceView: real-time (E, L) diagram
- [ ] NarrativeSystem: event detection + auto-cinematic camera
- [ ] Orbital Sonification: Web Audio API synth

**Milestone: Features no other N-body sim has. Roofline display is live and accurate.**

### Stage 5 — Platform & Polish
- [ ] GPU calibration pass → adaptive quality tier selection
- [ ] Thermal monitoring + dynamic quality adjustment
- [ ] WebGL2 fallback (transform feedback GPGPU)
- [ ] Touch handler: attract, repel, vortex, pinch-shockwave gestures
- [ ] GyroscopeHandler: tilt phone → gravity direction
- [ ] MobileUI: bottom sheet, touch-friendly sliders
- [ ] URLState: encode all sim params in URL hash (shareable link)
- [ ] Export: screenshot (PNG), video (MediaRecorder API)
- [ ] Battery API: reduce quality if battery < 20%

**Milestone: Works on all target platforms. Shareable. Exportable.**

---

## Key Performance Numbers

| Metric | Value | Hardware |
|--------|-------|----------|
| Force eval time (tiled, N=10K) | ~2ms | Apple M2 |
| Yoshida 4th order (4 × force) | ~8ms | Apple M2 |
| Bloom pipeline (full, 5 levels) | ~2ms | Apple M2 |
| Total frame budget | 16.67ms | 60fps |
| Target frame time | ~12ms | M2 (leaves margin) |
| Arithmetic intensity (tiled) | ~80 FLOP/byte | — |
| Memory for N=10K | ~800 KB | — |
| Maximum N (M2 GPU) | ~16,000 | 60fps |
| Maximum N (iPhone 15 Pro) | ~10,000 | 60fps |
| Maximum N (iPhone 13) | ~6,000 | 60fps |

---

## What Makes This The Best In The World

1. **Tiled O(N²) WebGPU** — same algorithm used in CUDA N-body research papers, now in a browser
2. **Yoshida 4th order** — astrophysics-grade symplectic integrator, orbits never decay
3. **Live Roofline model** — first N-body sim to show GPU performance on the Roofline while running
4. **Gravitational wave rings** — first web N-body to visualize quadrupole GW emission
5. **Phase space view** — live (E, L) diagram alongside the simulation
6. **Auto-cinematic camera** — AI event detection, camera directs itself
7. **Scientifically accurate ICs** — Plummer, King, Miyamoto-Nagai, NFW
8. **3D + logarithmic depth** — true 3D physics with proper depth buffer
9. **Gyroscope gravity** — physically interact via device tilt on mobile
10. **Conservation monitoring** — shows integrator quality live, energy drift < 0.01%

No existing web N-body simulation has more than 2-3 of these. We have all 10.

---

## Precision Decisions

| Computation | Precision | Reason |
|------------|-----------|--------|
| Force accumulation | float32 | Catastrophic cancellation risk with float16 |
| Position integration | float32 | Accumulation of small dt steps requires precision |
| Bloom render targets | float16 | Perceptually lossless, half bandwidth |
| Vertex attributes | float16 (view-space) | Sufficient for rasterization, half bandwidth |
| Energy reduction | float32 | Need precision for conservation monitoring |
| Timestamp results | uint64 | GPU native timestamp resolution |

---

*Ready to build. Start with Stage 1: force_tiled.wgsl + device init + buffer management.*
