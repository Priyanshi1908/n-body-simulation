/**
 * Auto-Cinematic Event Detection
 * Scans particle data for interesting events and announces them.
 */
export class NarrativeSystem {
  private el:      HTMLElement;
  private textEl:  HTMLElement;
  private timer:   ReturnType<typeof setTimeout> | null = null;
  private cooldown = 0; // frames

  constructor() {
    this.el     = document.getElementById('narrative')!;
    this.textEl = document.getElementById('narrative-text')!;
  }

  /** Analyse particle state and emit narrative events. */
  analyse(
    positions:  Float32Array,
    velocities: Float32Array,
    N: number,
    _G: number,
    frame: number,
  ): { ejection?: [number, number, number] } {
    if (this.cooldown > 0) { this.cooldown--; return {}; }

    const events: { type: string; pos?: [number, number, number] }[] = [];

    // Find max speed particle (potential ejection)
    let maxSpeed = 0;
    let maxIdx   = 0;
    for (let i = 0; i < N; i++) {
      const vx = velocities[i * 4], vy = velocities[i * 4 + 1], vz = velocities[i * 4 + 2];
      const sp = vx * vx + vy * vy + vz * vz;
      if (sp > maxSpeed) { maxSpeed = sp; maxIdx = i; }
    }
    const speed = Math.sqrt(maxSpeed);

    if (speed > 15 && frame % 300 === 0) {
      const px = positions[maxIdx * 4], py = positions[maxIdx * 4 + 1], pz = positions[maxIdx * 4 + 2];
      events.push({ type: 'ejection', pos: [px, py, pz] });
    }

    // Detect close pair (approximation: check a sample)
    if (frame % 120 === 0 && N > 10) {
      const i = Math.floor(Math.random() * N);
      const j = Math.floor(Math.random() * N);
      if (i !== j) {
        const dx = positions[i*4] - positions[j*4];
        const dy = positions[i*4+1] - positions[j*4+1];
        const dz = positions[i*4+2] - positions[j*4+2];
        if (dx*dx + dy*dy + dz*dz < 25) {
          events.push({ type: 'encounter' });
        }
      }
    }

    if (events.length === 0) return {};

    const ev = events[0];
    const messages: Record<string, string[]> = {
      ejection: [
        '⚡ Gravitational slingshot — particle ejected at escape velocity',
        '⚡ Three-body interaction — particle escaping the system',
        '⚡ High-velocity ejection detected',
      ],
      encounter: [
        '✦ Close gravitational encounter detected',
        '✦ Near-collision — watch for energy exchange',
        '✦ Gravitational scattering event in progress',
      ],
    };
    const msgs = messages[ev.type] ?? ['Event detected'];
    this._show(msgs[Math.floor(Math.random() * msgs.length)]);
    this.cooldown = 180;

    return ev.pos ? { ejection: ev.pos } : {};
  }

  private _show(text: string) {
    if (this.timer) clearTimeout(this.timer);
    this.textEl.textContent = text;
    this.el.classList.remove('hidden');
    this.timer = setTimeout(() => this.el.classList.add('hidden'), 4000);
  }
}
