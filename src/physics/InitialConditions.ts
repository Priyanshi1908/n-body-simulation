/** Returns [positions: Float32Array, velocities: Float32Array] each of length N*4 */
export type ICResult = { positions: Float32Array; velocities: Float32Array };

export interface ICParams {
  N: number;
  G: number;
}

// ── Utility math ──
function randNormal(): number {
  // Box-Muller transform
  const u = 1 - Math.random();
  const v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function allocate(N: number): ICResult {
  return {
    positions:  new Float32Array(N * 4),
    velocities: new Float32Array(N * 4),
  };
}

// ── Galaxy — Miyamoto-Nagai disk ──
export function galaxy({ N, G }: ICParams, options: {
  centralMass?: number;
  diskRadius?: number;
  diskHeight?: number;
  spinDir?: 1 | -1;
  cx?: number; cy?: number; cz?: number;
  vx?: number; vy?: number; vz?: number;
} = {}): ICResult {
  const {
    centralMass = 1000,
    diskRadius  = 160,
    diskHeight  = 8,
    spinDir     = 1,
    cx = 0, cy = 0, cz = 0,
    vx = 0, vy = 0, vz = 0,
  } = options;

  const ic = allocate(N);
  const { positions: pos, velocities: vel } = ic;

  // Particle 0: central massive body (black hole / galactic center)
  pos[0] = cx; pos[1] = cy; pos[2] = cz; pos[3] = centralMass;
  vel[0] = vx; vel[1] = vy; vel[2] = vz; vel[3] = 0;

  for (let i = 1; i < N; i++) {
    // Exponential radial distribution
    const u  = Math.random();
    const r  = diskRadius * (-Math.log(1 - u * 0.99)) * 0.3;
    const θ  = Math.random() * 2 * Math.PI;

    // Slight arm structure (2-arm spiral)
    const arm = Math.floor(Math.random() * 2) * Math.PI;
    const θfinal = θ + arm * 0.2 + r * 0.015;

    const x = cx + r * Math.cos(θfinal);
    const z = cz + r * Math.sin(θfinal);
    const y = cy + randNormal() * diskHeight;

    const mass = 0.5 + Math.random() * 1.0;
    pos[i * 4 + 0] = x;
    pos[i * 4 + 1] = y;
    pos[i * 4 + 2] = z;
    pos[i * 4 + 3] = mass;

    // Circular orbit velocity: v = sqrt(G * M_enclosed / r)
    const Menc  = centralMass + i * mass * 0.5; // approximate enclosed mass
    const vcirc = Math.sqrt(G * Menc / Math.max(r, 5));
    const vpert = 0.08 * vcirc;

    // Perpendicular to radius in XZ plane (tangential) + small random perturbation
    vel[i * 4 + 0] = vx + spinDir * (-Math.sin(θfinal) * vcirc + randNormal() * vpert);
    vel[i * 4 + 1] = vy + randNormal() * vpert * 0.3;
    vel[i * 4 + 2] = vz + spinDir * ( Math.cos(θfinal) * vcirc + randNormal() * vpert);
    vel[i * 4 + 3] = 0;
  }

  return ic;
}

// ── Galaxy Collision — two counter-rotating disks ──
export function collision({ N, G }: ICParams): ICResult {
  const half = Math.floor(N / 2);
  const g1   = galaxy({ N: half,     G }, { centralMass: 800, diskRadius: 120, spinDir:  1, cx: -180, cz: 0, vx:  0.6, vz: 0.2 });
  const g2   = galaxy({ N: N - half, G }, { centralMass: 800, diskRadius: 120, spinDir: -1, cx:  180, cz: 0, vx: -0.6, vz: -0.2 });

  const ic = allocate(N);
  ic.positions.set(g1.positions,  0);
  ic.positions.set(g2.positions,  half * 4);
  ic.velocities.set(g1.velocities, 0);
  ic.velocities.set(g2.velocities, half * 4);
  return ic;
}

// ── Plummer Sphere (globular cluster) ──
export function cluster({ N, G }: ICParams, options: {
  totalMass?: number;
  a?: number; // Plummer scale radius
} = {}): ICResult {
  const { totalMass = N * 1.0, a = 60 } = options;
  const ic = allocate(N);
  const { positions: pos, velocities: vel } = ic;

  const particleMass = totalMass / N;
  const escapeVelScale = Math.sqrt(G * totalMass / a);

  for (let i = 0; i < N; i++) {
    // Sample from Plummer DF: r = a / sqrt(u^(-2/3) - 1)
    const u  = Math.random();
    const r  = a / Math.sqrt(Math.pow(u, -2 / 3) - 1);

    // Random direction on sphere
    const cosθ = 2 * Math.random() - 1;
    const sinθ = Math.sqrt(1 - cosθ * cosθ);
    const φ    = 2 * Math.PI * Math.random();

    pos[i * 4 + 0] = r * sinθ * Math.cos(φ);
    pos[i * 4 + 1] = r * cosθ;
    pos[i * 4 + 2] = r * sinθ * Math.sin(φ);
    pos[i * 4 + 3] = particleMass;

    // Velocity from virial theorem: <KE> = 0.5 * <|PE|>
    // v_rms ~ sqrt(G * M / a) * 0.7
    const vscale = escapeVelScale * 0.35;
    vel[i * 4 + 0] = randNormal() * vscale;
    vel[i * 4 + 1] = randNormal() * vscale;
    vel[i * 4 + 2] = randNormal() * vscale;
    vel[i * 4 + 3] = 0;
  }

  return ic;
}

// ── Solar System — star + planets ──
export function solarSystem({ N, G }: ICParams): ICResult {
  const ic   = allocate(N);
  const { positions: pos, velocities: vel } = ic;

  // Central star
  const starMass = 2000;
  pos[0] = 0; pos[1] = 0; pos[2] = 0; pos[3] = starMass;
  vel[0] = 0; vel[1] = 0; vel[2] = 0; vel[3] = 0;

  // Planet belts with moons
  const belts = [
    { r: 40,  spread: 3,  count: Math.floor(N * 0.03), mass: 50 },
    { r: 80,  spread: 4,  count: Math.floor(N * 0.04), mass: 80 },
    { r: 130, spread: 8,  count: Math.floor(N * 0.10), mass: 1.5 },
    { r: 200, spread: 10, count: Math.floor(N * 0.15), mass: 1.2 },
    { r: 300, spread: 20, count: Math.floor(N * 0.35), mass: 1.0 },
  ];

  let idx = 1;
  for (const belt of belts) {
    const beltCount = Math.min(belt.count, N - idx);
    for (let i = 0; i < beltCount && idx < N; i++) {
      const θ    = Math.random() * 2 * Math.PI;
      const r    = belt.r + (Math.random() - 0.5) * belt.spread * 2;
      const incl = (Math.random() - 0.5) * 0.2;

      const x = r * Math.cos(θ);
      const z = r * Math.sin(θ);
      const y = r * Math.sin(incl);

      pos[idx * 4 + 0] = x;
      pos[idx * 4 + 1] = y;
      pos[idx * 4 + 2] = z;
      pos[idx * 4 + 3] = belt.mass;

      const vcirc = Math.sqrt(G * starMass / r);
      vel[idx * 4 + 0] = -Math.sin(θ) * vcirc;
      vel[idx * 4 + 1] = 0;
      vel[idx * 4 + 2] =  Math.cos(θ) * vcirc;
      vel[idx * 4 + 3] = 0;
      idx++;
    }
  }

  // Remaining particles: asteroid belt
  for (; idx < N; idx++) {
    const r = 160 + Math.random() * 60;
    const θ = Math.random() * 2 * Math.PI;
    pos[idx * 4 + 0] = r * Math.cos(θ);
    pos[idx * 4 + 1] = (Math.random() - 0.5) * 5;
    pos[idx * 4 + 2] = r * Math.sin(θ);
    pos[idx * 4 + 3] = 0.3 + Math.random() * 0.4;
    const vcirc = Math.sqrt(G * starMass / r);
    vel[idx * 4 + 0] = -Math.sin(θ) * vcirc;
    vel[idx * 4 + 1] = 0;
    vel[idx * 4 + 2] =  Math.cos(θ) * vcirc;
    vel[idx * 4 + 3] = 0;
  }

  return ic;
}

// ── Black Hole Feast — dense cluster + massive central BH ──
export function blackHole({ N, G }: ICParams): ICResult {
  const ic = allocate(N);
  const { positions: pos, velocities: vel } = ic;

  const bhMass = 5000;
  pos[0] = 0; pos[1] = 0; pos[2] = 0; pos[3] = bhMass;
  vel[0] = 0; vel[1] = 0; vel[2] = 0; vel[3] = 0;

  for (let i = 1; i < N; i++) {
    const r   = 20 + Math.random() * 200;
    const cosθ = 2 * Math.random() - 1;
    const sinθ = Math.sqrt(1 - cosθ * cosθ);
    const φ   = 2 * Math.PI * Math.random();

    pos[i * 4 + 0] = r * sinθ * Math.cos(φ);
    pos[i * 4 + 1] = r * cosθ;
    pos[i * 4 + 2] = r * sinθ * Math.sin(φ);
    pos[i * 4 + 3] = 0.5 + Math.random();

    const vcirc = Math.sqrt(G * bhMass / r);
    const tang  = [
      -Math.sin(φ),
      0,
       Math.cos(φ)
    ];
    vel[i * 4 + 0] = tang[0] * vcirc * 0.8 + randNormal() * vcirc * 0.1;
    vel[i * 4 + 1] = tang[1] * vcirc * 0.8 + randNormal() * vcirc * 0.1;
    vel[i * 4 + 2] = tang[2] * vcirc * 0.8 + randNormal() * vcirc * 0.1;
    vel[i * 4 + 3] = 0;
  }

  return ic;
}

// ── Big Bang — radial expansion from a point ──
export function bigBang({ N }: ICParams): ICResult {
  const ic = allocate(N);
  const { positions: pos, velocities: vel } = ic;

  for (let i = 0; i < N; i++) {
    const r   = Math.random() * 5;  // very tight start
    const cosθ = 2 * Math.random() - 1;
    const sinθ = Math.sqrt(1 - cosθ * cosθ);
    const φ   = 2 * Math.PI * Math.random();

    const dx  = sinθ * Math.cos(φ);
    const dy  = cosθ;
    const dz  = sinθ * Math.sin(φ);

    pos[i * 4 + 0] = r * dx + randNormal() * 0.5;
    pos[i * 4 + 1] = r * dy + randNormal() * 0.5;
    pos[i * 4 + 2] = r * dz + randNormal() * 0.5;
    pos[i * 4 + 3] = 0.3 + Math.random() * 1.5;

    const speed = 1.0 + Math.random() * 3.0;
    vel[i * 4 + 0] = dx * speed + randNormal() * 0.3;
    vel[i * 4 + 1] = dy * speed + randNormal() * 0.3;
    vel[i * 4 + 2] = dz * speed + randNormal() * 0.3;
    vel[i * 4 + 3] = 0;
  }

  return ic;
}

// ── Chaos — random positions, zero velocity ──
export function chaos({ N }: ICParams): ICResult {
  const ic = allocate(N);
  const { positions: pos, velocities: vel } = ic;

  for (let i = 0; i < N; i++) {
    pos[i * 4 + 0] = (Math.random() - 0.5) * 300;
    pos[i * 4 + 1] = (Math.random() - 0.5) * 300;
    pos[i * 4 + 2] = (Math.random() - 0.5) * 300;
    pos[i * 4 + 3] = 0.2 + Math.random() * 2.0;

    vel[i * 4 + 0] = randNormal() * 0.2;
    vel[i * 4 + 1] = randNormal() * 0.2;
    vel[i * 4 + 2] = randNormal() * 0.2;
    vel[i * 4 + 3] = 0;
  }

  return ic;
}

export type SceneName = 'galaxy' | 'collision' | 'cluster' | 'solar' | 'blackhole' | 'bigbang';

export function buildScene(name: SceneName, params: ICParams): ICResult {
  switch (name) {
    case 'galaxy':    return galaxy(params);
    case 'collision': return collision(params);
    case 'cluster':   return cluster(params);
    case 'solar':     return solarSystem(params);
    case 'blackhole': return blackHole(params);
    case 'bigbang':   return bigBang(params);
    default:          return galaxy(params);
  }
}
